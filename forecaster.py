#!/usr/bin/env python3
"""
Corduroy v2 Superforecaster Council & Empirical Calibration Engine:
  - 2-stage agentic research planner (generates targeted base-rate + latest-news queries)
  - Heterogeneous 3-model council (automatically uses gemini-4-neon + gemini-3.1-pro-preview
    + gemini-3.8-flash when Ultra credits are active, gracefully falling back to free-tier
    gemini-3.8-flash / gemini-3.5-flash-lite with exponential backoff on 429/503!)
  - Optional native Google Search Grounding (ENABLE_GOOGLE_SEARCH=1)
  - Horizon-aware anti-overconfidence log-odds shrinkage (0.84x long-horizon -> 0.96x near-close)
  - +18% numeric/discrete tail widening around median to eliminate narrow-interval log-loss
"""
from __future__ import annotations

import json
import math
import os
import re
import statistics
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone


def prob_to_logit(p: float) -> float:
    p = max(0.005, min(0.995, p))
    return math.log(p / (1.0 - p))


def logit_to_prob(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def horizon_shrink_factor(
    scheduled_resolve_iso: str | None,
    now_utc: datetime | None = None,
    has_strong_research: bool = False,
) -> float:
    """
    Research-aware horizon shrinkage factor based on time remaining until resolution:
      - With strong live research (2-angle Search + Gap-Fill / Primary Sources):
          <= 24h:   0.99
          <= 7d:    0.96
          <= 30d:   0.93
          > 30d:    0.90  (gentle calibration — avoids neutering well-researched favorites!)
      - Without live research (sparse/offline):
          <= 24h:   0.97
          <= 72h:   0.93
          <= 14d:   0.88
          > 14d:    0.82  (strong protection against blind tail blowups)
    """
    if not scheduled_resolve_iso:
        return 0.93 if has_strong_research else 0.86
    try:
        now = now_utc or datetime.now(timezone.utc)
        target_dt = datetime.fromisoformat(scheduled_resolve_iso.replace("Z", "+00:00"))
        hours_left = (target_dt - now).total_seconds() / 3600.0
        if has_strong_research:
            if hours_left <= 24:
                return 0.99
            if hours_left <= 168:
                return 0.96
            if hours_left <= 720:
                return 0.93
            return 0.90
        if hours_left <= 24:
            return 0.97
        if hours_left <= 72:
            return 0.93
        if hours_left <= 336:
            return 0.88
        return 0.82
    except Exception:
        return 0.93 if has_strong_research else 0.86


def aggregate_binary_log_odds(probs: list[float], shrink: float = 0.88, weights: list[float] | None = None) -> float:
    """Aggregate ensemble binary probabilities in log-odds space with skill weights, shrinkage, and [0.02, 0.98] safety clipping."""
    if not probs:
        return 0.5
    logits = [prob_to_logit(p) for p in probs]
    if weights and len(weights) == len(logits) and sum(weights) > 0:
        w_sum = sum(weights)
        mean_logit = sum(w * l for w, l in zip(weights, logits)) / w_sum
    else:
        mean_logit = sum(logits) / len(logits)
    final_p = logit_to_prob(mean_logit * shrink)
    return round(max(0.02, min(0.98, final_p)), 4)


def aggregate_multiple_choice(
    options: list[str],
    pass_dicts: list[dict[str, float]],
    min_prob: float = 0.005,
    temperature: float = 1.12,
    weights: list[float] | None = None,
) -> dict[str, float]:
    """
    Pool multiple-choice probability distributions using skill-weighted geometric mean (log-prob pooling)
    with slight temperature softening (>1.0 guards against overconfident 0% blowups),
    floor enforcement, and exact sum-to-1.0 normalization.
    """
    if not options:
        return {}
    if not pass_dicts:
        even = round(1.0 / len(options), 4)
        out = {opt: even for opt in options}
        out[options[0]] = round(1.0 - sum(out[o] for o in options[1:]), 4)
        return out

    w_list = weights if (weights and len(weights) == len(pass_dicts) and sum(weights) > 0) else [1.0] * len(pass_dicts)
    w_sum = sum(w_list)

    raw_scores: dict[str, float] = {}
    for opt in options:
        vals = [max(min_prob, min(0.99, float(d.get(opt, min_prob)))) for d in pass_dicts]
        mean_log = sum(w * math.log(v) for w, v in zip(w_list, vals)) / w_sum
        raw_scores[opt] = math.exp(mean_log / max(1.0, temperature))

    total = sum(raw_scores.values()) or 1.0
    probs = {opt: max(min_prob, raw_scores[opt] / total) for opt in options}
    total2 = sum(probs.values())
    normalized = {opt: round(probs[opt] / total2, 4) for opt in options}

    drift = round(1.0 - sum(normalized.values()), 4)
    if drift != 0:
        top_opt = max(normalized, key=lambda k: normalized[k])
        normalized[top_opt] = round(normalized[top_opt] + drift, 4)
    return normalized


def widen_percentiles(pcts: dict[int, float], expansion: float = 1.15) -> dict[int, float]:
    """
    Expand all non-median percentiles symmetrically around P50 median by `expansion`
    to counter well-documented LLM interval narrowness on continuous/discrete forecasts.
    """
    med = float(pcts[50])
    out: dict[int, float] = {50: med}
    for k, v in pcts.items():
        if k == 50:
            continue
        out[k] = med + (float(v) - med) * expansion
    return out


def _pchip_slopes(xs: list[float], ys: list[float]) -> list[float]:
    """Fritsch-Carlson monotone cubic Hermite slopes (C1 smooth, strictly shape-preserving, zero overshoot)."""
    n = len(xs)
    if n < 2:
        return [0.0] * n
    hs = [xs[i + 1] - xs[i] for i in range(n - 1)]
    deltas = [(ys[i + 1] - ys[i]) / hs[i] if hs[i] > 0 else 0.0 for i in range(n - 1)]
    if n == 2:
        return [deltas[0], deltas[0]]

    ds = [0.0] * n
    for k in range(1, n - 1):
        if deltas[k - 1] <= 0.0 or deltas[k] <= 0.0:
            ds[k] = 0.0
        else:
            w1 = 2.0 * hs[k] + hs[k - 1]
            w2 = hs[k] + 2.0 * hs[k - 1]
            ds[k] = (w1 + w2) / (w1 / deltas[k - 1] + w2 / deltas[k])

    d0 = ((2.0 * hs[0] + hs[1]) * deltas[0] - hs[0] * deltas[1]) / (hs[0] + hs[1])
    if d0 <= 0.0:
        d0 = 0.0
    elif d0 > 3.0 * deltas[0]:
        d0 = 3.0 * deltas[0]
    ds[0] = d0

    dn = ((2.0 * hs[-1] + hs[-2]) * deltas[-1] - hs[-1] * deltas[-2]) / (hs[-1] + hs[-2])
    if dn <= 0.0:
        dn = 0.0
    elif dn > 3.0 * deltas[-1]:
        dn = 3.0 * deltas[-1]
    ds[-1] = dn
    return ds


def _pchip_eval(xs: list[float], ys: list[float], ds: list[float], x: float) -> float:
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    lo, hi = 0, len(xs) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if xs[mid] <= x:
            lo = mid
        else:
            hi = mid
    h = xs[lo + 1] - xs[lo]
    if h <= 0:
        return ys[lo]
    t = (x - xs[lo]) / h
    t2 = t * t
    t3 = t2 * t
    h00 = 2.0 * t3 - 3.0 * t2 + 1.0
    h10 = t3 - 2.0 * t2 + t
    h01 = -2.0 * t3 + 3.0 * t2
    h11 = t3 - t2
    return h00 * ys[lo] + h10 * h * ds[lo] + h01 * ys[lo + 1] + h11 * h * ds[lo + 1]


def metaculus_grid_x(
    index: int,
    range_min: float,
    range_max: float,
    zero_point: float | None = None,
) -> float:
    t = index / 200.0
    if zero_point is None:
        return range_min + t * (range_max - range_min)
    denom = range_min - zero_point
    numer = range_max - zero_point
    if denom == 0 or numer / denom <= 0:
        return range_min + t * (range_max - range_min)
    return zero_point + denom * ((numer / denom) ** t)


def build_monotonic_cdf(
    percentiles: dict[int, float],
    range_min: float,
    range_max: float,
    open_lower: bool = False,
    open_upper: bool = False,
    zero_point: float | None = None,
    continuous_range: list[float] | None = None,
    p_below_min: float | None = None,
    p_above_max: float | None = None,
) -> list[float]:
    """
    Build a smooth, strictly monotonic Metaculus CDF using Fritsch-Carlson PCHIP interpolation.
    Directly honors explicit open-bound tail probabilities (`p_below_min`, `p_above_max`) when provided.
    """
    grid_xs = (
        [float(x) for x in continuous_range]
        if continuous_range and len(continuous_range) >= 2
        else [metaculus_grid_x(i, range_min, range_max, zero_point=zero_point) for i in range(201)]
    )
    n_pts = len(grid_xs)
    span = range_max - range_min if range_max > range_min else 1.0
    eps_x = max(1e-6, span * 0.002)

    pts = sorted((float(v), p / 100.0) for p, v in percentiles.items())
    cleaned: list[tuple[float, float]] = []
    for val, cp in pts:
        if cleaned and val <= cleaned[-1][0]:
            val = cleaned[-1][0] + eps_x
        cleaned.append((val, cp))

    has_explicit_bounds = (open_lower and p_below_min is not None) or (open_upper and p_above_max is not None)
    if has_explicit_bounds:
        y_low = max(0.002, min(0.70, float(p_below_min))) if (open_lower and p_below_min is not None) else (0.01 if open_lower else 0.0)
        y_high = 1.0 - max(0.002, min(0.70, float(p_above_max))) if (open_upper and p_above_max is not None) else (0.99 if open_upper else 1.0)
        if y_low >= y_high - 0.04:
            scale = 0.90 / max(1e-6, y_low + (1.0 - y_high))
            y_low = round(y_low * scale, 4) if open_lower else 0.0
            y_high = round(1.0 - (1.0 - y_high) * scale, 4) if open_upper else 1.0

        anchors: list[tuple[float, float]] = [(range_min, y_low)]
        for val, cp in cleaned:
            if range_min + eps_x < val < range_max - eps_x and y_low + 0.005 < cp < y_high - 0.005:
                if val > anchors[-1][0] + eps_x * 0.5 and cp > anchors[-1][1] + 0.002:
                    anchors.append((val, cp))
        anchors.append((range_max, y_high))
    else:
        low_tail = 0.01 if open_lower else 0.0
        high_tail = 0.99 if open_upper else 1.0
        anchors = []
        if not cleaned or cleaned[0][0] > range_min - span * 0.15:
            anchors.append((range_min - span * 0.15, low_tail))
        for val, cp in cleaned:
            if not anchors or (val > anchors[-1][0] + eps_x * 0.5 and cp > anchors[-1][1] + 0.001):
                anchors.append((val, cp))
        if anchors[-1][0] < range_max + span * 0.15 and anchors[-1][1] < high_tail:
            anchors.append((range_max + span * 0.15, high_tail))
        elif len(anchors) < 2:
            anchors = [(range_min, low_tail), (range_max, high_tail)]

    xs = [a[0] for a in anchors]
    ys = [a[1] for a in anchors]
    ds = _pchip_slopes(xs, ys)
    cdf = [_pchip_eval(xs, ys, ds, x) for x in grid_xs]

    cdf[0] = max(0.001, min(0.95, cdf[0])) if open_lower else 0.0
    cdf[-1] = min(0.999, max(0.05, cdf[-1])) if open_upper else 1.0

    for i in range(1, n_pts - 1):
        min_val = cdf[i - 1] + 5e-5
        max_val = min(cdf[i - 1] + 0.55, cdf[-1] - (n_pts - 1 - i) * 5e-5)
        cdf[i] = max(min_val, min(max_val, cdf[i]))

    cdf[-1] = max(cdf[-2] + 5e-5, cdf[-1]) if open_upper else 1.0
    return [round(v, 5) for v in cdf]


build_monotonic_cdf_201 = build_monotonic_cdf


def _get_council_specs() -> list[tuple[str, str, float]]:
    """
    Frontier 3-seat council (model, thinking_level, weight):
      - When USE_ULTRA_CREDITS=1:
          Seat 1: gemini-4-neon (MAX,  weight 0.45) — Evidence & Primary-Source Analyst
          Seat 2: SEAT2_MODEL if set with matching API key (e.g., "openrouter:anthropic/claude-sonnet-4.5"
                  or "openrouter:openai/o3"), otherwise gemini-4-neon (HIGH, weight 0.30) — Base-Rate Statistician
          Seat 3: gemini-4-neon (HIGH, weight 0.25) — Adversarial Red-Teamer
      - Can also be fully overridden via COUNCIL_MODELS="m1,m2,m3".
    """
    raw = os.environ.get("COUNCIL_MODELS", "").strip()
    if raw:
        parts = [p.strip() for p in raw.split(",") if p.strip()]
        if len(parts) >= 3:
            return [(parts[0], "MAX", 0.45), (parts[1], "HIGH", 0.30), (parts[2], "HIGH", 0.25)]
    if os.environ.get("USE_ULTRA_CREDITS", "").lower() in ("1", "true", "yes"):
        seat2 = "gemini-4-neon"
        seat2_override = os.environ.get("SEAT2_MODEL", "").strip()
        if seat2_override:
            if seat2_override.startswith("openrouter:") and os.environ.get("OPENROUTER_API_KEY"):
                seat2 = seat2_override
            elif seat2_override.startswith("openai:") and os.environ.get("OPENAI_API_KEY"):
                seat2 = seat2_override
            elif not seat2_override.startswith(("openrouter:", "openai:")):
                seat2 = seat2_override
        return [
            ("gemini-4-neon", "MAX", 0.45),
            (seat2, "HIGH", 0.30),
            ("gemini-4-neon", "HIGH", 0.25),
        ]
    return [
        ("gemini-3.8-flash", "LOW", 0.40),
        ("gemini-3.5-flash-lite", "", 0.30),
        ("gemini-3.8-flash", "LOW", 0.30),
    ]


def _call_openai_compat(base_url: str, api_key: str, model: str, system_prompt: str, user_prompt: str) -> tuple[str, str]:
    body = {
        "model": model,
        "temperature": 0.35,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    req = urllib.request.Request(
        base_url,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "HTTP-Referer": "https://www.metaculus.com/",
            "X-Title": "Corduroy FutureEval Forecaster",
        },
        method="POST",
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    txt = data["choices"][0]["message"]["content"]
    print(f"    [LLM] {model} (external) OK in {time.time()-t0:.1f}s", flush=True)
    return txt, model


def call_llm(
    system_prompt: str,
    user_prompt: str,
    preferred_model: str | None = None,
    allow_search: bool = False,
    thinking_level: str | None = None,
) -> tuple[str, str]:
    """
    Call Gemini, OpenRouter (`openrouter:<model>`), or OpenAI (`openai:<model>`) with automatic
    exponential-backoff retries and graceful fallback back to Gemini so a single provider hiccup
    never breaks a forecast. Returns (response_text, model_used).
    """
    gemini_key = os.environ.get("GEMINI_API_KEY")
    openrouter_key = os.environ.get("OPENROUTER_API_KEY")
    openai_key = os.environ.get("OPENAI_API_KEY")

    # Explicit multi-lab routing (e.g. Seat 2 using Claude/OpenAI via OpenRouter)
    if preferred_model and preferred_model.startswith("openrouter:") and openrouter_key:
        ext_model = preferred_model.split(":", 1)[1].strip()
        try:
            return _call_openai_compat(
                "https://openrouter.ai/api/v1/chat/completions",
                openrouter_key,
                ext_model,
                system_prompt,
                user_prompt,
            )
        except Exception as e:
            print(f"    [LLM] OpenRouter {ext_model} ERR ({e}) -> falling back to Gemini", flush=True)
            preferred_model = "gemini-4-neon" if os.environ.get("USE_ULTRA_CREDITS", "").lower() in ("1", "true", "yes") else "gemini-3.8-flash"
    elif preferred_model and preferred_model.startswith("openai:") and openai_key:
        ext_model = preferred_model.split(":", 1)[1].strip()
        try:
            return _call_openai_compat(
                "https://api.openai.com/v1/chat/completions",
                openai_key,
                ext_model,
                system_prompt,
                user_prompt,
            )
        except Exception as e:
            print(f"    [LLM] OpenAI {ext_model} ERR ({e}) -> falling back to Gemini", flush=True)
            preferred_model = "gemini-4-neon" if os.environ.get("USE_ULTRA_CREDITS", "").lower() in ("1", "true", "yes") else "gemini-3.8-flash"

    if gemini_key:
        primary = preferred_model or os.environ.get("LLM_MODEL", "gemini-3.8-flash")
        if primary.startswith(("openrouter:", "openai:")):
            primary = "gemini-4-neon" if os.environ.get("USE_ULTRA_CREDITS", "").lower() in ("1", "true", "yes") else "gemini-3.8-flash"
        fallback_chain = [primary] + [m for m in ("gemini-3.1-pro-preview", "gemini-3.8-flash", "gemini-3.5-flash-lite") if m != primary]
        use_search = allow_search and os.environ.get("ENABLE_GOOGLE_SEARCH", "").lower() in ("1", "true", "yes")
        last_err: Exception | None = None

        for model in fallback_chain:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={gemini_key}"
            lvl = thinking_level if (model == primary and thinking_level) else (
                "HIGH" if ("neon" in model or "pro" in model) else ("LOW" if "3.8-flash" in model else "")
            )
            if use_search and "3.8-flash" in model:
                lvl = "LOW"
            gen_cfg: dict = {"temperature": 0.35, "maxOutputTokens": 32768 if "neon" in model else 16384}
            if not use_search:
                gen_cfg["responseMimeType"] = "application/json"
            if lvl and ("neon" in model or "pro" in model or "3.8-flash" in model):
                gen_cfg["thinkingConfig"] = {"thinkingLevel": lvl}
            body: dict = {
                "system_instruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "generationConfig": gen_cfg,
            }
            if use_search:
                body["tools"] = [{"google_search": {}}]

            req_timeout = 210 if "neon" in model else (120 if "pro" in model else 45)
            for attempt in range(2):
                req = urllib.request.Request(
                    url,
                    data=json.dumps(body).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                t0 = time.time()
                try:
                    with urllib.request.urlopen(req, timeout=req_timeout) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                    parts = data["candidates"][0]["content"]["parts"]
                    non_thought = [p.get("text", "") for p in parts if not p.get("thought") and p.get("text")]
                    text = "".join(non_thought) if non_thought else "".join(p.get("text", "") for p in parts)
                    if text.strip():
                        print(f"    [LLM] {model} ({lvl or 'default'}, search={use_search}) OK in {time.time()-t0:.1f}s", flush=True)
                        return text, f"{model}:{lvl}" if lvl else model
                except urllib.error.HTTPError as e:
                    last_err = e
                    print(f"    [LLM] {model} ({lvl or 'default'}, search={use_search}) HTTP {e.code} in {time.time()-t0:.1f}s", flush=True)
                    if e.code in (500, 502, 503, 504):
                        time.sleep(2.0 * (attempt + 1))
                        continue
                    if e.code == 429 and attempt == 0 and model == fallback_chain[-1]:
                        time.sleep(3.0)
                        continue
                    break
                except Exception as e:
                    last_err = e
                    print(f"    [LLM] {model} ({lvl or 'default'}, search={use_search}) ERR {e} in {time.time()-t0:.1f}s", flush=True)
                    time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"All Gemini attempts failed: {last_err}")

    if openrouter_key or openai_key:
        api_key = openrouter_key or openai_key
        base = "https://openrouter.ai/api/v1/chat/completions" if openrouter_key else "https://api.openai.com/v1/chat/completions"
        model = preferred_model or os.environ.get("LLM_MODEL", "google/gemini-3.8-flash" if openrouter_key else "gpt-4.1")
        body = {
            "model": model,
            "temperature": 0.35,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        req = urllib.request.Request(
            base,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"], model

    raise RuntimeError("Set GEMINI_API_KEY, OPENROUTER_API_KEY, or OPENAI_API_KEY.")


def parse_json_block(text: str) -> dict:
    cleaned = re.sub(r"```(?:json)?\s*", "", text).replace("```", "").strip()
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    dec = json.JSONDecoder()
    for i, ch in enumerate(cleaned):
        if ch == "{":
            try:
                obj, _ = dec.raw_decode(cleaned[i:])
                if isinstance(obj, dict):
                    return obj
            except Exception:
                continue
    raise ValueError(f"Could not extract JSON from LLM output: {text[:300]}")


def extract_question_contract(question: dict) -> dict:
    """
    Stage 0 Question Contract Pre-Parser (winning FutureEval bot pattern):
    Formalizes the exact metric, units/denominator, resolution deadline, subtle fine-print traps,
    and targeted status + base-rate search queries BEFORE research or forecasting begins.
    """
    sys_p = (
        "You are a precision forecasting contract parser. Given a Metaculus question, extract its exact "
        "resolution contract, targeted research queries, and optional official data identifiers so no fine-print "
        "trap is missed (e.g., announcement vs enactment, preliminary vs revised release, inclusive vs strict threshold, "
        "open-bound probability mass, exact denominator/time window). "
        "Return STRICT JSON ONLY:\n"
        '{"target_metric": "<concise exact target>", '
        '"units_and_denominator": "<exact units/window/denominator or N/A>", '
        '"resolution_deadline": "<exact date/trigger>", '
        '"resolution_traps": ["<trap 1>", "<trap 2>"], '
        '"fred_series_id": "<official FRED series ID like CPIAUCSL/UNRATE/FEDFUNDS if macroeconomic US series, else empty string>", '
        '"yahoo_ticker": "<Yahoo Finance ticker like ^GSPC/BTC-USD/TSLA/GC=F if financial market asset, else empty string>", '
        '"status_queries": ["<3-6 word current status query 1>", "<query 2>"], '
        '"base_rate_queries": ["<3-6 word historical base-rate query 1>", "<query 2>"]}'
    )
    user_p = (
        f"Title: {question.get('title')}\n"
        f"Type: {question.get('type')}\n"
        f"Open time: {question.get('open_time')}\n"
        f"Close time: {question.get('scheduled_close_time')}\n"
        f"Resolve time: {question.get('scheduled_resolve_time')}\n"
        f"Description: {(question.get('description') or '')[:1200]}\n"
        f"Resolution criteria: {(question.get('resolution_criteria') or '')[:1200]}\n"
        f"Fine print: {(question.get('fine_print') or '')[:700]}"
    )
    try:
        raw, _ = call_llm(sys_p, user_p, preferred_model="gemini-3.8-flash", allow_search=False, thinking_level="LOW")
        parsed = parse_json_block(raw)
        return {
            "target_metric": str(parsed.get("target_metric") or question.get("title") or "")[:240],
            "units_and_denominator": str(parsed.get("units_and_denominator") or "N/A")[:180],
            "resolution_deadline": str(parsed.get("resolution_deadline") or question.get("scheduled_resolve_time") or "")[:120],
            "resolution_traps": [str(t).strip()[:180] for t in (parsed.get("resolution_traps") or []) if str(t).strip()][:3],
            "fred_series_id": str(parsed.get("fred_series_id") or "").strip()[:25],
            "yahoo_ticker": str(parsed.get("yahoo_ticker") or "").strip()[:16],
            "status_queries": [str(q).strip()[:80] for q in (parsed.get("status_queries") or []) if str(q).strip()][:2],
            "base_rate_queries": [str(q).strip()[:80] for q in (parsed.get("base_rate_queries") or []) if str(q).strip()][:2],
        }
    except Exception:
        return {}


def plan_search_queries(question: dict, contract: dict | None = None) -> list[str]:
    """
    Return 2 crisp, high-signal Google News queries (1 status + 1 base-rate).
    Reuses Stage 0 Question Contract queries when available to avoid redundant LLM calls.
    """
    if contract:
        qs: list[str] = []
        if contract.get("status_queries"):
            qs.append(contract["status_queries"][0])
        if contract.get("base_rate_queries"):
            qs.append(contract["base_rate_queries"][0])
        if qs:
            return qs[:2]
    sys_p = (
        "You are a research planner for a forecasting tournament. Given a forecasting question, "
        "return 2 short, high-signal news search queries (3–6 words each): one for current status/breaking updates, "
        "one for historical base rates or official tracker data. "
        'Return STRICT JSON ONLY: {"queries": ["query 1", "query 2"]}'
    )
    user_p = f"Title: {question.get('title')}\nCriteria: {(question.get('resolution_criteria') or '')[:600]}"
    try:
        raw, _ = call_llm(sys_p, user_p, preferred_model="gemini-3.5-flash-lite", allow_search=False)
        parsed = parse_json_block(raw)
        qs = parsed.get("queries") or []
        return [str(q).strip() for q in qs if str(q).strip()][:2]
    except Exception:
        return []


def scrub_metaculus_leaks(text: str) -> str:
    """Hard compliance filter: remove any line referencing Metaculus community/crowd predictions."""
    safe_lines = [
        ln for ln in text.splitlines()
        if not re.search(
            r"metaculus.*(community|crowd|median|prediction|forecast\s+is)|community\s+prediction|crowd\s+median",
            ln,
            re.I,
        )
    ]
    return "\n".join(safe_lines).strip()


def fetch_grounded_web_brief(question: dict, contract: dict | None = None) -> str:
    """
    3-Angle Parallel Google Search Grounding powered by gemini-3.8-flash:LOW (~15-20s total):
      - Angle A: Breaking news, live status, official tracker figures & upcoming schedules.
      - Angle B: Historical base rates, prior cycles & official reference-class benchmarks.
      - Angle C: Early signals, specialist consensus & social rumors (sportsbooks/Pinnacle, CME FedWatch,
                 Cleveland Fed Inflation Nowcast, Atlanta Fed GDPNow, GitHub/HN/Reddit/X insider threads,
                 OSINT/NHC/JMA trackers) — strictly tagged [VERIFIED CONSENSUS / DATA] vs [UNVERIFIED SOCIAL RUMOR].
    Guided by the Stage 0 Question Contract and scrubbed of any Metaculus crowd leaks.
    """
    if os.environ.get("ENABLE_GOOGLE_SEARCH", "").lower() not in ("1", "true", "yes"):
        return ""
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    contract_hint = ""
    if contract:
        contract_hint = (
            f"\nTarget Metric: {contract.get('target_metric')}"
            f"\nUnits/Denominator: {contract.get('units_and_denominator')}"
            f"\nResolution Traps: {json.dumps(contract.get('resolution_traps') or [])}"
            f"\nSuggested Status Queries: {json.dumps(contract.get('status_queries') or [])}"
            f"\nSuggested Base-Rate Queries: {json.dumps(contract.get('base_rate_queries') or [])}"
        )
    base_user = (
        f"Current UTC time: {today}\n"
        f"Question: {question.get('title')}\n"
        f"Resolution criteria: {(question.get('resolution_criteria') or '')[:900]}\n"
        f"Fine print: {(question.get('fine_print') or '')[:400]}"
        f"{contract_hint}"
    )
    angles = [
        (
            "Current Status & Breaking Developments",
            "You are a breaking-news & primary-data web researcher for a forecasting tournament. "
            "Use Google Search to find the LATEST verified facts, current official tracker numbers, "
            "exact upcoming deadlines/meetings, and recent developments up to today. "
            "CRITICAL RULE: NEVER search for or report any Metaculus community prediction, crowd median, "
            "or Metaculus comment probabilities. Output 4-6 concise dated bullet points with concrete figures.",
        ),
        (
            "Historical Base Rates & Reference Classes",
            "You are a quantitative base-rate researcher for a forecasting tournament. "
            "Use Google Search to find HISTORICAL base rates, prior-year / prior-cycle outcomes, "
            "official historical distributions, and precedent frequency for this type of event. "
            "CRITICAL RULE: NEVER search for or report any Metaculus community prediction, crowd median, "
            "or Metaculus comment probabilities. Output 4-6 concise bullet points with historical numbers.",
        ),
        (
            "Early Signals, Specialist Consensus & Social Rumors",
            "You are an alternative-data & early-signal analyst for a forecasting tournament. "
            "Use Google Search to check domain-specific consensus and early signals NOT in mainstream headlines:\n"
            "- Sports: live sportsbook/bookmaker odds (Pinnacle, Bet365, Oddschecker, DraftKings) & beat-reporter injury/lineup news on X/Reddit.\n"
            "- Macro/Finance: CME FedWatch, Cleveland Fed Inflation Nowcast, Atlanta Fed GDPNow, Wall Street economist consensus.\n"
            "- AI/Tech: GitHub commits/changelogs, HuggingFace/LMSYS/OpenRouter leaderboards, Hacker News, r/LocalLLaMA, researcher posts on X.\n"
            "- Geopolitics/Science/Weather: OSINT trackers (ISW, Liveuamap, UKMTO, NHC/JTWC, JMA) and specialist Reddit/X threads.\n"
            "STRICT TAGGING RULE: Prefix EVERY bullet with either [VERIFIED CONSENSUS / DATA] or [UNVERIFIED SOCIAL RUMOR]. "
            "CRITICAL RULE: NEVER search for or report any Metaculus community prediction, crowd median, "
            "or Metaculus comment probabilities. Output 4-6 concise bullets (or 'No credible specialist signals found.').",
        ),
    ]

    def _run_angle(item: tuple[str, str]) -> tuple[str, str]:
        label, sys_p = item
        try:
            raw, _ = call_llm(sys_p, base_user, preferred_model="gemini-3.8-flash", allow_search=True, thinking_level="LOW")
            return label, scrub_metaculus_leaks(raw)[:1600]
        except Exception:
            return label, ""

    sections = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for label, txt in pool.map(_run_angle, angles):
            if txt:
                sections.append(f"### {label}\n{txt}")
    return "\n\n".join(sections)[:4600]


def run_research_gap_fill(question: dict, evidence: dict, contract: dict | None = None) -> str:
    """
    Stage 1.75 Iterative Gap-Fill Loop (top Metaculus winner differentiator):
      1. Fast `gemini-4-neon:LOW` Research Auditor inspects the Question Contract + Stage 1/1.5 dossier
         and identifies up to 2 concrete missing numbers, release dates, contradictions, or base-rate holes.
      2. If critical gaps exist and ENABLE_GOOGLE_SEARCH=1, executes 1 targeted follow-up Google Search
         Grounding pass via `gemini-3.8-flash:LOW` to close those exact gaps before the All-Neon council votes.
    """
    if os.environ.get("ENABLE_GOOGLE_SEARCH", "").lower() not in ("1", "true", "yes"):
        return ""
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    audit_sys = (
        "You are a senior forecasting research auditor. Inspect the Question Contract and gathered evidence. "
        "Identify ONLY concrete, high-impact missing facts (specific missing statistics, exact open/release dates, "
        "conflicting numbers, unverified official source status, or missing historical reference-class counts) "
        "that would meaningfully sharpen a probability forecast. If evidence is already complete, set has_critical_gaps=false. "
        "NEVER ask to look up Metaculus community predictions or crowd medians. "
        'Return STRICT JSON ONLY: {"has_critical_gaps": true/false, "follow_up_questions": ["<specific factual question 1>", "<question 2>"]}'
    )
    audit_user = (
        f"Current UTC time: {today}\n"
        f"Question: {question.get('title')}\n"
        f"Question Contract: {json.dumps(contract or {}, indent=2)}\n"
        f"Current Google Search Brief:\n{(evidence.get('google_search_brief') or '')[:2200]}\n"
        f"Primary Sources Count: {len(evidence.get('primary_sources') or [])}\n"
        f"Headlines: {json.dumps((evidence.get('news_headlines') or [])[:6])}\n"
        f"External Markets: {json.dumps((evidence.get('external_markets') or [])[:4])}"
    )
    try:
        audit_model = "gemini-4-neon" if os.environ.get("USE_ULTRA_CREDITS", "").lower() in ("1", "true", "yes") else "gemini-3.8-flash"
        raw_audit, _ = call_llm(audit_sys, audit_user, preferred_model=audit_model, allow_search=False, thinking_level="LOW")
        parsed = parse_json_block(raw_audit)
        if not parsed.get("has_critical_gaps"):
            return ""
        follow_ups = [str(q).strip() for q in (parsed.get("follow_up_questions") or []) if str(q).strip()][:2]
        if not follow_ups:
            return ""
    except Exception:
        return ""

    fill_sys = (
        "You are a targeted fact-checker for a forecasting tournament. Use Google Search to directly answer "
        "the specific follow-up research gaps below with verified numbers, dates, and official sources. "
        "CRITICAL RULE: NEVER search for or report any Metaculus community prediction, crowd median, "
        "or Metaculus comment probabilities. Output 3-5 concise bullet points directly answering each gap."
    )
    fill_user = (
        f"Current UTC time: {today}\n"
        f"Parent Question: {question.get('title')}\n"
        f"Targeted Gaps to Resolve:\n" + "\n".join(f"- {fq}" for fq in follow_ups)
    )
    try:
        raw_fill, _ = call_llm(fill_sys, fill_user, preferred_model="gemini-3.8-flash", allow_search=True, thinking_level="LOW")
        cleaned = scrub_metaculus_leaks(raw_fill)[:1600]
        if not cleaned:
            return ""
        gap_header = "Gaps targeted: " + " | ".join(follow_ups)
        return f"{gap_header}\n{cleaned}"
    except Exception:
        return ""


def detect_material_change(
    question: dict,
    prev_record: dict,
    new_evidence: dict,
    market_move_threshold: float = 0.08,
) -> tuple[bool, str]:
    """
    Cheap mid-life update gate:
      1. Zero-cost check: did any matched Polymarket/Kalshi/Manifold market move >= 8pp since last forecast?
      2. Ultra-cheap Flash Lite check (~$0.0003): do fresh headlines/primary sources contain a material
         breaking development since `last_forecasted_at` that warrants re-running the All-Neon council?
    """
    prev_odds = prev_record.get("last_market_odds") or {}
    for m in new_evidence.get("external_markets") or []:
        key = f"{m.get('platform') or 'market'}:{(m.get('question') or '')[:80]}"
        if key in prev_odds and m.get("yes_probability") is not None:
            try:
                old_p = float(prev_odds[key])
                new_p = float(m["yes_probability"])
                if abs(new_p - old_p) >= market_move_threshold:
                    return True, f"External market '{key}' moved {old_p*100:.1f}% -> {new_p*100:.1f}%"
            except (TypeError, ValueError):
                pass

    headlines = new_evidence.get("news_headlines") or []
    sources = new_evidence.get("primary_sources") or []
    if not headlines and not sources:
        return False, "No fresh headlines or primary-source updates"

    sys_p = (
        "You decide whether a forecasting bot should spend compute to update an existing forecast. "
        "Compare the prior forecast summary against fresh headlines/primary sources. "
        "Answer true ONLY if there is a concrete, verified new event, official announcement, data release, "
        "or status shift AFTER the prior forecast timestamp that would realistically move the forecast by >=5 percentage points. "
        'Return STRICT JSON ONLY: {"should_update": true/false, "reason": "<1 short sentence>"}'
    )
    user_p = (
        f"Question: {question.get('title')}\n"
        f"Prior forecast timestamp: {prev_record.get('last_forecasted_at')}\n"
        f"Prior forecast summary: {(prev_record.get('last_summary') or '')[:600]}\n"
        f"Fresh headlines: {json.dumps(headlines[:8])}\n"
        f"Fresh primary source excerpts: {json.dumps([{'url': s['url'], 'excerpt': s['excerpt'][:500]} for s in sources[:2]])}"
    )
    try:
        raw, _ = call_llm(sys_p, user_p, preferred_model="gemini-3.5-flash-lite", allow_search=False)
        parsed = parse_json_block(raw)
        return bool(parsed.get("should_update", False)), str(parsed.get("reason", ""))[:140]
    except Exception as e:
        return False, f"Change-detector skipped ({e})"


def _build_context(question: dict, evidence: dict) -> str:
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    contract = evidence.get("question_contract") or {}
    contract_section = f"Formal Question Contract (pay close attention to traps/units):\n{json.dumps(contract, indent=2)}\n" if contract else ""
    quant_series = evidence.get("quant_series") or []
    quant_section = f"Official Quantitative Time-Series Data (FRED / Yahoo Finance — compute trends & volatility directly from these exact numbers):\n{json.dumps(quant_series, indent=2)}\n" if quant_series else ""
    web_brief = evidence.get("google_search_brief") or ""
    web_section = f"Live 3-Angle Google Search Grounding Brief (Status + Base Rates + Early Signals/Rumors):\n{web_brief}\n" if web_brief else ""
    gap_brief = evidence.get("gap_fill_brief") or ""
    gap_section = f"Targeted Gap-Fill Follow-Up Research:\n{gap_brief}\n" if gap_brief else ""
    return (
        f"Current UTC time: {today}\n"
        f"Question: {question['title']}\n"
        f"Type: {question['type']} | Score type: {question.get('default_score_type')}\n"
        f"Open time: {question.get('open_time')}\n"
        f"Close time: {question.get('scheduled_close_time')}\n"
        f"Resolve time: {question.get('scheduled_resolve_time')}\n"
        f"{contract_section}"
        f"Description: {question.get('description', '')[:1600]}\n"
        f"Resolution criteria: {question.get('resolution_criteria', '')[:1600]}\n"
        f"Fine print: {question.get('fine_print', '')[:900]}\n"
        f"{quant_section}"
        f"{web_section}"
        f"{gap_section}"
        f"Live Primary Resolution-Source Pages: {json.dumps(evidence.get('primary_sources', []), indent=2)}\n"
        f"Recent News Headlines: {json.dumps(evidence.get('news_headlines', []), indent=2)}\n"
        "External Prediction Markets (check exact date & criteria equivalence: weight high-liquidity exact matches strongly, ignore mismatched or thin markets): "
        f"{json.dumps(evidence.get('external_markets', []), indent=2)}\n"
    )


ROLES = [
    (
        "Evidence & Primary-Source Analyst",
        "focus on INSIDE VIEW live primary resolution-source data, FRED/Yahoo stochastic bands, Google Search Grounding facts, exact fine print, and verified external market/sportsbook/nowcast consensus (de-vig sharp bookmaker odds or anchor on high-liquidity exact-match markets/nowcasts; treat [UNVERIFIED SOCIAL RUMOR] cautiously as a modest 5-10pp shift unless corroborated).",
        False,
    ),
    (
        "Base-Rate Statistician",
        "focus on OUTSIDE VIEW base rates, historical reference classes, quantitative Fermi arithmetic, and remaining time decay before looking at headlines.",
        False,
    ),
    (
        "Adversarial Red-Teamer",
        "challenge status-quo bias, discount sensational [UNVERIFIED SOCIAL RUMOR] hype, spot resolution edge cases/traps in the Question Contract, and protect against overconfident tail blowups.",
        False,
    ),
]


def _moderator_model() -> tuple[str, str]:
    if os.environ.get("USE_ULTRA_CREDITS", "").lower() in ("1", "true", "yes"):
        return "gemini-4-neon", "MAX"
    return "gemini-3.8-flash", "LOW"


def _run_council_parallel(tasks: list[tuple[str, str, str, bool, str]]) -> list[tuple[str, str]]:
    """Run the 3 frontier council LLM calls concurrently."""
    def _one(args: tuple[str, str, str, bool, str]) -> tuple[str, str]:
        sys_p, user_p, target_model, allow_search, lvl = args
        return call_llm(sys_p, user_p, preferred_model=target_model, allow_search=allow_search, thinking_level=lvl)

    with ThreadPoolExecutor(max_workers=len(tasks)) as pool:
        return list(pool.map(_one, tasks))


def forecast_binary_ensemble(question: dict, evidence: dict) -> dict:
    context = _build_context(question, evidence)
    specs = _get_council_specs()
    tasks = []
    weights = []
    for (role_name, guidance, allow_search), (target_model, lvl, weight) in zip(ROLES, specs):
        sys_p = (
            f"You are a calibrated Tetlock superforecaster ({role_name}). {guidance} "
            'Return STRICT JSON ONLY: {"probability": <float 0.01..0.99>, "rationale": "<2-3 concise sentences>"}'
        )
        tasks.append((sys_p, context, target_model, allow_search, lvl))
        weights.append(weight)

    results = _run_council_parallel(tasks)
    passes = []
    for (role_name, _, _), (raw, used_model) in zip(ROLES, results):
        parsed = parse_json_block(raw)
        p = max(0.01, min(0.99, float(parsed["probability"])))
        passes.append({"role": role_name, "model": used_model, "probability": p, "rationale": parsed.get("rationale", "")})

    has_research = bool(
        evidence.get("google_search_brief")
        or evidence.get("gap_fill_brief")
        or evidence.get("primary_sources")
        or evidence.get("quant_series")
    )
    shrink = horizon_shrink_factor(
        question.get("scheduled_resolve_time") or question.get("scheduled_close_time"),
        has_strong_research=has_research,
    )
    seat_ps = [x["probability"] for x in passes]
    pooled_raw = aggregate_binary_log_odds(seat_ps, shrink=1.0, weights=weights)

    # Stage 2.5 Disagreement-Triggered Cross-Exam Moderator (only fires when council spread >= 15pp)
    mod_note = ""
    if max(seat_ps) - min(seat_ps) >= 0.15:
        mod_model, mod_lvl = _moderator_model()
        debate_summary = "\n".join(
            f"- {x['role']} [{x['model']}]: {x['probability']*100:.1f}% — {x['rationale']}" for x in passes
        )
        mod_sys = (
            "You are the Chief Forecaster adjudicating a sharp disagreement among 3 expert forecasters. "
            "Cross-examine their arguments against the Question Contract, fine print, and verified numbers. "
            "Identify which side missed a key fact, base rate, or resolution trap, and output the single best calibrated probability. "
            'Return STRICT JSON ONLY: {"probability": <float 0.01..0.99>, "rationale": "<2-3 concise sentences explaining the resolution of the split>"}'
        )
        try:
            raw_mod, used_mod = call_llm(
                mod_sys,
                f"{context}\n\nCouncil First-Pass Estimates (spread={(max(seat_ps)-min(seat_ps))*100:.1f}pp):\n{debate_summary}",
                preferred_model=mod_model,
                allow_search=False,
                thinking_level=mod_lvl,
            )
            mod_parsed = parse_json_block(raw_mod)
            mod_p = max(0.01, min(0.99, float(mod_parsed["probability"])))
            final_p = aggregate_binary_log_odds([mod_p, pooled_raw], shrink=shrink, weights=[0.60, 0.40])
            mod_note = f"\n- **Cross-Exam Moderator [`{used_mod}`] ({mod_p*100:.1f}%):** {mod_parsed.get('rationale', '')}"
        except Exception:
            final_p = aggregate_binary_log_odds(seat_ps, shrink=shrink, weights=weights)
    else:
        final_p = aggregate_binary_log_odds(seat_ps, shrink=shrink, weights=weights)

    summary = "\n".join(f"- **{x['role']} [`{x['model']}`] ({x['probability']*100:.1f}%):** {x['rationale']}" for x in passes) + mod_note
    comment = f"**Corduroy v5 Frontier Council: {final_p*100:.1f}%** *(calibration `{shrink:.2f}x`)*\n\n{summary}"
    return {
        "type": "binary",
        "probability": final_p,
        "shrink": shrink,
        "passes": passes,
        "comment": comment,
    }


def forecast_multiple_choice_ensemble(question: dict, evidence: dict) -> dict:
    options = question.get("options") or []
    context = _build_context(question, evidence) + f"\nExact Options: {json.dumps(options)}\n"
    specs = _get_council_specs()
    tasks = []
    weights = []
    for (role_name, guidance, allow_search), (target_model, lvl, weight) in zip(ROLES, specs):
        sys_p = (
            f"You are a calibrated Tetlock superforecaster ({role_name}). {guidance} "
            f"Assign probabilities summing to 1.0 across EXACTLY these option keys: {json.dumps(options)}. "
            'Return STRICT JSON ONLY: {"probabilities": {"<exact_option>": <float>}, "rationale": "<2-3 concise sentences>"}'
        )
        tasks.append((sys_p, context, target_model, allow_search, lvl))
        weights.append(weight)

    results = _run_council_parallel(tasks)
    pass_dicts = []
    rationales = []
    for (role_name, _, _), (raw, used_model) in zip(ROLES, results):
        parsed = parse_json_block(raw)
        pass_dicts.append(parsed.get("probabilities") or {})
        rationales.append((f"{role_name} [`{used_model}`]", parsed.get("rationale", "")))

    # Check max spread across any single option -> fire Moderator if >= 15pp
    max_opt_spread = 0.0
    for opt in options:
        vals = [float(d.get(opt, 0.0)) for d in pass_dicts]
        if vals:
            max_opt_spread = max(max_opt_spread, max(vals) - min(vals))

    if max_opt_spread >= 0.15 and options:
        mod_model, mod_lvl = _moderator_model()
        debate_lines = "\n".join(
            f"- {r}: {json.dumps(d)} — {t}" for (r, t), d in zip(rationales, pass_dicts)
        )
        mod_sys = (
            "You are the Chief Forecaster adjudicating a disagreement among 3 expert forecasters on a multiple-choice question. "
            f"Assign calibrated probabilities summing to 1.0 across EXACTLY: {json.dumps(options)}. "
            'Return STRICT JSON ONLY: {"probabilities": {"<exact_option>": <float>}, "rationale": "<2-3 concise sentences>"}'
        )
        try:
            raw_mod, used_mod = call_llm(
                mod_sys,
                f"{context}\n\nCouncil First-Pass Estimates (max option spread={max_opt_spread*100:.1f}pp):\n{debate_lines}",
                preferred_model=mod_model,
                allow_search=False,
                thinking_level=mod_lvl,
            )
            mod_parsed = parse_json_block(raw_mod)
            mod_probs = mod_parsed.get("probabilities") or {}
            if mod_probs:
                pooled_raw = aggregate_multiple_choice(options, pass_dicts, temperature=1.0, weights=weights)
                final_probs = aggregate_multiple_choice(options, [mod_probs, pooled_raw], weights=[0.60, 0.40])
                rationales.append((f"Cross-Exam Moderator [`{used_mod}`]", mod_parsed.get("rationale", "")))
            else:
                final_probs = aggregate_multiple_choice(options, pass_dicts, weights=weights)
        except Exception:
            final_probs = aggregate_multiple_choice(options, pass_dicts, weights=weights)
    else:
        final_probs = aggregate_multiple_choice(options, pass_dicts, weights=weights)

    prob_lines = "\n".join(f"- `{k}`: **{v*100:.1f}%**" for k, v in final_probs.items())
    rat_lines = "\n".join(f"- **{r}:** {t}" for r, t in rationales)
    comment = f"**Corduroy v5 Multiple-Choice Council:**\n{prob_lines}\n\n{rat_lines}"
    return {
        "type": "multiple_choice",
        "probabilities": final_probs,
        "rationales": rationales,
        "comment": comment,
    }


def forecast_numeric_ensemble(question: dict, evidence: dict) -> dict:
    scaling = question.get("scaling") or {}
    r_min = float(scaling.get("range_min", 0.0))
    r_max = float(scaling.get("range_max", 100.0))
    zero_pt = scaling.get("zero_point")
    open_low = bool(question.get("open_lower_bound", False))
    open_high = bool(question.get("open_upper_bound", False))

    context = (
        _build_context(question, evidence)
        + f"\nNumeric Range: [{r_min}, {r_max}] | open_lower={open_low} | open_upper={open_high} | log_zero_point={zero_pt}\n"
    )
    specs = _get_council_specs()
    pct_keys = [5, 10, 20, 35, 50, 65, 80, 90, 95]
    collected: dict[int, list[float]] = {k: [] for k in pct_keys}
    below_vals: list[float] = []
    above_vals: list[float] = []
    tasks = []
    weights = []
    bound_fields = ""
    if open_low:
        bound_fields += ', "p_below_min": <float 0.005..0.60 probability outcome is strictly below range_min>'
    if open_high:
        bound_fields += ', "p_above_max": <float 0.005..0.60 probability outcome is strictly above range_max>'

    for (role_name, guidance, allow_search), (target_model, lvl, weight) in zip(ROLES, specs):
        sys_p = (
            f"You are a calibrated Tetlock superforecaster ({role_name}). {guidance} "
            "Provide strictly increasing 5th, 10th, 20th, 35th, 50th (median), 65th, 80th, 90th, and 95th percentile estimates "
            "for the final resolution value. Ensure realistic uncertainty tails so 90% of outcomes truly fall inside [p05, p95]. "
            "If open_lower or open_upper is true, explicitly estimate the exact out-of-bounds tail probabilities p_below_min / p_above_max. "
            'Return STRICT JSON ONLY: {"p05": <float>, "p10": <float>, "p20": <float>, "p35": <float>, "p50": <float>, '
            f'"p65": <float>, "p80": <float>, "p90": <float>, "p95": <float>{bound_fields}, "rationale": "<2-3 concise sentences>"}}'
        )
        tasks.append((sys_p, context, target_model, allow_search, lvl))
        weights.append(weight)

    results = _run_council_parallel(tasks)
    rationales = []
    for (role_name, _, _), (raw, used_model) in zip(ROLES, results):
        parsed = parse_json_block(raw)
        for k in pct_keys:
            key_a = f"p{k:02d}"
            key_b = f"p{k}"
            collected[k].append(float(parsed[key_a] if key_a in parsed else parsed[key_b]))
        if open_low and "p_below_min" in parsed and parsed["p_below_min"] is not None:
            below_vals.append(max(0.002, min(0.65, float(parsed["p_below_min"]))))
        if open_high and "p_above_max" in parsed and parsed["p_above_max"] is not None:
            above_vals.append(max(0.002, min(0.65, float(parsed["p_above_max"]))))
        rationales.append((f"{role_name} [`{used_model}`]", parsed.get("rationale", "")))

    w_sum = sum(weights) or 1.0
    raw_pcts = {k: sum(w * v for w, v in zip(weights, collected[k])) / w_sum for k in pct_keys}
    p_below = (sum(w * v for w, v in zip(weights, below_vals)) / sum(weights[:len(below_vals)])) if below_vals else None
    p_above = (sum(w * v for w, v in zip(weights, above_vals)) / sum(weights[:len(above_vals)])) if above_vals else None

    # Disagreement-Triggered Cross-Exam Moderator on numeric/discrete if seat medians diverge sharply
    medians = collected[50]
    span = max(1e-6, r_max - r_min)
    med_spread = max(medians) - min(medians)
    if med_spread >= max(0.25 * abs(raw_pcts[50]), 0.15 * span):
        mod_model, mod_lvl = _moderator_model()
        debate_lines = "\n".join(
            f"- {r}: P05={collected[5][i]:.2f}, P50={collected[50][i]:.2f}, P95={collected[95][i]:.2f} — {t}"
            for i, (r, t) in enumerate(rationales)
        )
        mod_sys = (
            "You are the Chief Forecaster adjudicating a large disagreement among 3 expert forecasters on a numeric question. "
            "Cross-examine their math, base rates, and resolution criteria, and output a resolved 9-percentile distribution. "
            'Return STRICT JSON ONLY: {"p05": <float>, "p10": <float>, "p20": <float>, "p35": <float>, "p50": <float>, '
            f'"p65": <float>, "p80": <float>, "p90": <float>, "p95": <float>{bound_fields}, "rationale": "<2-3 concise sentences>"}}'
        )
        try:
            raw_mod, used_mod = call_llm(
                mod_sys,
                f"{context}\n\nCouncil First-Pass Estimates (median spread={med_spread:.2f}):\n{debate_lines}",
                preferred_model=mod_model,
                allow_search=False,
                thinking_level=mod_lvl,
            )
            mod_parsed = parse_json_block(raw_mod)
            for k in pct_keys:
                key_a, key_b = f"p{k:02d}", f"p{k}"
                mv = float(mod_parsed[key_a] if key_a in mod_parsed else mod_parsed[key_b])
                raw_pcts[k] = 0.60 * mv + 0.40 * raw_pcts[k]
            if open_low and mod_parsed.get("p_below_min") is not None:
                mv_low = max(0.002, min(0.65, float(mod_parsed["p_below_min"])))
                p_below = 0.60 * mv_low + 0.40 * (p_below if p_below is not None else mv_low)
            if open_high and mod_parsed.get("p_above_max") is not None:
                mv_high = max(0.002, min(0.65, float(mod_parsed["p_above_max"])))
                p_above = 0.60 * mv_high + 0.40 * (p_above if p_above is not None else mv_high)
            rationales.append((f"Cross-Exam Moderator [`{used_mod}`]", mod_parsed.get("rationale", "")))
        except Exception:
            pass

    widened_pcts = widen_percentiles(raw_pcts, expansion=1.15)
    cdf = build_monotonic_cdf(
        widened_pcts,
        range_min=r_min,
        range_max=r_max,
        open_lower=open_low,
        open_upper=open_high,
        zero_point=float(zero_pt) if zero_pt is not None else None,
        continuous_range=scaling.get("continuous_range"),
        p_below_min=p_below,
        p_above_max=p_above,
    )
    tail_note = ""
    if p_below is not None or p_above is not None:
        bits = []
        if p_below is not None:
            bits.append(f"P(<{r_min})=`{p_below*100:.1f}%`")
        if p_above is not None:
            bits.append(f"P(>{r_max})=`{p_above*100:.1f}%`")
        tail_note = " | " + ", ".join(bits)
    rat_lines = "\n".join(f"- **{r}:** {t}" for r, t in rationales)
    comment = (
        f"**Corduroy v5 {question.get('type', 'numeric').title()} Frontier PCHIP Council (+15% tails):** "
        f"P05=`{widened_pcts[5]:.2f}`, P20=`{widened_pcts[20]:.2f}`, **Median=`{widened_pcts[50]:.2f}`**, "
        f"P80=`{widened_pcts[80]:.2f}`, P95=`{widened_pcts[95]:.2f}`{tail_note}\n\n{rat_lines}"
    )
    grid_xs = (
        [float(x) for x in scaling["continuous_range"]]
        if scaling.get("continuous_range") and len(scaling["continuous_range"]) >= 2
        else [metaculus_grid_x(i, r_min, r_max, zero_point=float(zero_pt) if zero_pt is not None else None) for i in range(201)]
    )
    return {
        "type": question.get("type", "numeric"),
        "percentiles": widened_pcts,
        "p_below_min": p_below,
        "p_above_max": p_above,
        "cdf": cdf,
        "grid_xs": grid_xs,
        "range_min": r_min,
        "range_max": r_max,
        "rationales": rationales,
        "comment": comment,
    }


def forecast_question(question: dict, evidence: dict) -> dict:
    qtype = question.get("type")
    if qtype == "binary":
        return forecast_binary_ensemble(question, evidence)
    if qtype == "multiple_choice":
        return forecast_multiple_choice_ensemble(question, evidence)
    if qtype in ("numeric", "discrete"):
        return forecast_numeric_ensemble(question, evidence)
    raise ValueError(f"Unsupported question type: {qtype}")
