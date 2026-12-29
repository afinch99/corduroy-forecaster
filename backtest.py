#!/usr/bin/env python3
"""
Corduroy v3 Out-of-Sample Calibration Backtester.
Evaluates the All-Neon 3-persona council on recently resolved real-world binary forecasting questions
(Polymarket politics/economy/tech/geopolitics resolved in Dec 2026, since Metaculus hides `resolution`
from bot tokens) with ENABLE_GOOGLE_SEARCH=0 (zero live-web leakage), sweeping binary log-odds
shrinkage [0.78, 0.85, 0.92, 0.96, 1.00] to empirically tune calibration before Jan 25, 2027.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from forecaster import aggregate_binary_log_odds, forecast_binary_ensemble

NOISE_WORDS = (
    "tweet", "truth social", "up or down", "5-minute", "15-minute", "counter-strike",
    "dota", "valorant", "vs.", "o/u ", "spread:", "both teams", "nba", "nfl", "nhl",
    "fear & greed", "bitcoin above", "eth above", "solana above", "xrp above",
)


def load_dotenv() -> None:
    env_path = Path(__file__).parent / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())


def fetch_resolved_polymarket(limit: int = 8) -> list[dict]:
    """Fetch clean, high-volume, non-sports/non-tweet resolved real-world binary questions."""
    tags = ("economy", "tech", "politics", "geopolitics")
    seen_events: set[str] = set()
    candidates: list[dict] = []

    for tag in tags:
        url = (
            f"https://gamma-api.polymarket.com/events?closed=true&tag_slug={tag}"
            "&limit=25&order=closedTime&ascending=false"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "CorduroyBacktest/3.0", "Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                events = json.loads(resp.read().decode("utf-8"))
        except Exception:
            continue

        for ev in events:
            slug = ev.get("slug") or str(ev.get("id"))
            if slug in seen_events:
                continue
            for m in ev.get("markets") or []:
                title = (m.get("question") or "").strip()
                tl = title.lower()
                if not title or any(w in tl for w in NOISE_WORDS):
                    continue
                if float(m.get("volumeNum") or 0) < 15000:
                    continue
                try:
                    prices = [float(x) for x in json.loads(m.get("outcomePrices") or "[]")]
                except Exception:
                    continue
                if len(prices) != 2 or not (prices[0] > 0.99 or prices[1] > 0.99):
                    continue
                seen_events.add(slug)
                candidates.append({
                    "question_id": m.get("id"),
                    "title": title,
                    "type": "binary",
                    "tag": tag,
                    "scheduled_close_time": m.get("endDate"),
                    "scheduled_resolve_time": m.get("endDate"),
                    "actual_resolve_time": m.get("closedTime") or m.get("endDate"),
                    "description": (m.get("description") or ev.get("description") or "")[:1400],
                    "resolution_criteria": (m.get("description") or "")[:1200],
                    "fine_print": "",
                    "resolution": 1 if prices[0] > 0.99 else 0,
                })
                break

    # Interleave YES and NO for a balanced calibration sample
    yes_q = [q for q in candidates if q["resolution"] == 1]
    no_q = [q for q in candidates if q["resolution"] == 0]
    balanced: list[dict] = []
    for i in range(max(len(yes_q), len(no_q))):
        if i < len(yes_q):
            balanced.append(yes_q[i])
        if i < len(no_q):
            balanced.append(no_q[i])
    return balanced[:limit]


def main() -> None:
    load_dotenv()
    # Hard disable live web search so backtest cannot Google post-resolution outcomes
    os.environ["ENABLE_GOOGLE_SEARCH"] = "0"

    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=6)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()

    qs = fetch_resolved_polymarket(limit=args.limit)
    print(f"Loaded {len(qs)} clean recently resolved binary questions (Search OFF, balanced Yes/No).")
    if not qs:
        return

    weights = [0.45, 0.30, 0.25]
    shrink_grid = [0.78, 0.85, 0.92, 0.96, 1.00]
    scores: dict[float, list[tuple[float, float]]] = {s: [] for s in shrink_grid}

    def _eval_one(q: dict) -> tuple[dict, list[float]]:
        res = forecast_binary_ensemble(q, {"primary_sources": [], "news_headlines": [], "external_markets": []})
        return q, [x["probability"] for x in res["passes"]]

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        results = list(pool.map(_eval_one, qs))

    print("\n=== Per-Question Results (All-Neon Council, Search OFF) ===")
    for idx, (q, seat_ps) in enumerate(results, 1):
        y = q["resolution"]
        p_raw = aggregate_binary_log_odds(seat_ps, shrink=1.00, weights=weights)
        p_85 = aggregate_binary_log_odds(seat_ps, shrink=0.85, weights=weights)
        print(
            f"[{idx}/{len(results)}] [{q['tag']:11s}] y={y} | seats={[round(x, 2) for x in seat_ps]} "
            f"| raw={p_raw:.3f} | s0.85={p_85:.3f} | {q['title'][:65]}"
        )
        for s in shrink_grid:
            ps = aggregate_binary_log_odds(seat_ps, shrink=s, weights=weights)
            brier = (ps - y) ** 2
            log_s = math.log(ps if y == 1 else (1.0 - ps))
            scores[s].append((brier, log_s))

    print("\n=== Empirical Calibration Sweep ===")
    print(f"{'Shrink':>8} | {'Mean Brier':>11} | {'Mean Log Score':>15}")
    print("-" * 42)
    for s in shrink_grid:
        mb = sum(x[0] for x in scores[s]) / len(scores[s])
        ml = sum(x[1] for x in scores[s]) / len(scores[s])
        print(f"{s:8.2f} | {mb:11.4f} | {ml:15.4f}")
    print("\nReference baselines: Random 50/50 -> Brier=0.2500, Log=-0.6931 | Strong -> Brier<0.15, Log>-0.45")


if __name__ == "__main__":
    main()
