#!/usr/bin/env python3
"""
Corduroy v2 Evidence & Primary-Source Research Engine (100% FutureEval rule-compliant):
  1. Direct Primary Resolution-Source Reader: extracts non-Metaculus URLs from
     resolution_criteria/fine_print/description and fetches live page content/tables.
  2. Multi-Query News Pipeline: runs targeted base-rate + latest-news Google News RSS queries.
  3. External Market Odds: matches live Polymarket, Kalshi, and Manifold markets.
  Strictly blocks metaculus.com URLs so it NEVER reads Metaculus Community Prediction!
"""
from __future__ import annotations

import csv
import html
import io
import json
import math
import re
import statistics
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone


STOP = {
    "will", "the", "be", "in", "on", "at", "by", "of", "to", "a", "an", "for", "or", "and",
    "before", "after", "end", "during", "than", "more", "less", "any", "this", "that", "from",
    "with", "have", "has", "does", "what", "who", "when", "where", "which", "how", "many",
    "much", "between", "least", "most", "next", "first", "new", "year", "month", "day",
    "leave", "office", "these", "there", "their", "about", "into", "over", "under", "formally",
    "question", "resolves", "resolve", "according", "based", "reported", "number", "average",
}

URL_RX = re.compile(r"https?://[^\s\)\]>\"'`]+", re.I)
FRED_URL_RX = re.compile(r"fred\.stlouisfed\.org/series/([A-Za-z0-9_]+)", re.I)

COMMON_TICKER_HINTS = [
    (r"\bs&p\s*500\b|\bsp500\b", "^GSPC"),
    (r"\bnasdaq[\s-]*100\b|\bnasdaq composite\b|\bnasdaq\b", "^IXIC"),
    (r"\bdow jones\b|\bdjia\b", "^DJI"),
    (r"\bbitcoin\b|\bbtc\b", "BTC-USD"),
    (r"\bethereum\b|\beth\b", "ETH-USD"),
    (r"\bsolana\b|\bsol\b", "SOL-USD"),
    (r"\bcrude oil\b|\bwti\b", "CL=F"),
    (r"\bgold price\b|\bspot gold\b|\bprice of gold\b", "GC=F"),
    (r"\b10-year treasury\b|\b10y treasury\b", "^TNX"),
    (r"\bnvidia\b|\bnvda\b", "NVDA"),
    (r"\btesla\b|\btsla\b", "TSLA"),
    (r"\bapple\b|\baapl\b", "AAPL"),
]

_POLY_CACHE: list[dict] | None = None
_KALSHI_CACHE: list[dict] | None = None


def extract_keywords(title: str, max_words: int = 6) -> list[str]:
    words = re.findall(r"[A-Za-z0-9]{3,}", title)
    out = []
    for w in words:
        lw = w.lower()
        if lw in STOP:
            continue
        if lw not in out:
            out.append(lw)
        if len(out) >= max_words:
            break
    return out


def extract_primary_source_urls(question: dict, max_urls: int = 3) -> list[str]:
    """
    Extract official primary resolution-source URLs referenced in the question text.
    Explicitly blocks metaculus.com to guarantee zero Community Prediction leakage.
    """
    blob = "\n".join([
        question.get("resolution_criteria") or "",
        question.get("fine_print") or "",
        question.get("description") or "",
    ])
    found: list[str] = []
    seen: set[str] = set()
    for m in URL_RX.finditer(blob):
        u = m.group(0).rstrip(".,;:!?")
        try:
            host = urllib.parse.urlparse(u).hostname or ""
        except Exception:
            continue
        host_l = host.lower()
        # Hard guardrail: NEVER fetch metaculus.com or binary/media files
        if not host_l or "metaculus.com" in host_l:
            continue
        if re.search(r"\.(png|jpg|jpeg|gif|svg|pdf|zip|mp4|mp3)$", u, re.I):
            continue
        if u not in seen:
            seen.add(u)
            found.append(u)
        if len(found) >= max_urls:
            break
    return found


def fetch_clean_webpage_text(url: str, max_chars: int = 2800) -> dict | None:
    """Fetch a public resolution-source URL and preserve HTML tables as readable pipe-delimited rows."""
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (compatible; CorduroyForecaster/5.0)",
            "Accept": "text/html,application/json,text/plain;q=0.9,*/*;q=0.5",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            ctype = (resp.headers.get("Content-Type") or "").lower()
            raw = resp.read(450_000).decode("utf-8", errors="replace")
        if "json" in ctype or "csv" in ctype or "text/plain" in ctype:
            text = raw[:max_chars]
        else:
            cleaned = re.sub(r"<(script|style|noscript|svg|nav|footer)[^>]*>[\s\S]*?</\1>", " ", raw, flags=re.I)
            # Preserve HTML data tables and list/paragraph structure cleanly
            cleaned = re.sub(r"</t[dh]>", " | ", cleaned, flags=re.I)
            cleaned = re.sub(r"</(tr|p|li|h[1-6]|div)>|<br\s*/?>", "\n", cleaned, flags=re.I)
            cleaned = re.sub(r"<[^>]+>", " ", cleaned)
            cleaned = html.unescape(cleaned)
            lines = [re.sub(r"[ \t]+", " ", ln).strip(" |") for ln in cleaned.splitlines()]
            lines = [ln for ln in lines if ln]
            text = "\n".join(lines)[:max_chars]
        if len(text) < 40:
            return None
        return {"url": url, "excerpt": text}
    except Exception:
        return None


def extract_fred_series_ids(question: dict, contract: dict | None = None) -> list[str]:
    """Extract official FRED series IDs from resolution URLs or the Stage 0 Question Contract."""
    blob = "\n".join([
        question.get("resolution_criteria") or "",
        question.get("fine_print") or "",
        question.get("description") or "",
    ])
    ids: list[str] = []
    for m in FRED_URL_RX.finditer(blob):
        sid = m.group(1).upper()
        if sid not in ids:
            ids.append(sid)
    if contract:
        hint = str(contract.get("fred_series_id") or "").strip().upper()
        if hint and re.fullmatch(r"[A-Z0-9_]{3,25}", hint) and hint not in ids:
            ids.append(hint)
    return ids[:2]


def _horizon_days(question: dict, default_days: float = 30.0) -> float:
    iso = question.get("scheduled_resolve_time") or question.get("scheduled_close_time")
    if not iso:
        return default_days
    try:
        dt = datetime.fromisoformat(str(iso).replace("Z", "+00:00"))
        days = (dt - datetime.now(timezone.utc)).total_seconds() / 86400.0
        return max(1.0, min(3650.0, days))
    except Exception:
        return default_days


def compute_lognormal_band(price: float, annual_vol_pct: float, horizon_days: float) -> dict:
    """Exact log-normal price quantile band over `horizon_days` using realized annualized volatility."""
    sigma = max(0.01, float(annual_vol_pct) / 100.0)
    t = max(1.0, float(horizon_days)) / 365.0
    sd = sigma * math.sqrt(t)
    return {
        "horizon_days": round(float(horizon_days), 1),
        "p10": round(price * math.exp(-1.2816 * sd), 4),
        "p25": round(price * math.exp(-0.6745 * sd), 4),
        "p50": round(price, 4),
        "p75": round(price * math.exp(0.6745 * sd), 4),
        "p90": round(price * math.exp(1.2816 * sd), 4),
    }


def compute_normal_drift_band(latest_val: float, change_mean: float, change_std: float, periods_ahead: int) -> dict:
    """Exact Normal random-walk-with-drift quantile band `k` periods ahead for macro time series."""
    k = max(1, int(periods_ahead))
    proj_mean = latest_val + k * change_mean
    proj_sd = math.sqrt(k) * max(1e-6, change_std)
    return {
        "periods_ahead": k,
        "p10": round(proj_mean - 1.2816 * proj_sd, 4),
        "p25": round(proj_mean - 0.6745 * proj_sd, 4),
        "p50": round(proj_mean, 4),
        "p75": round(proj_mean + 0.6745 * proj_sd, 4),
        "p90": round(proj_mean + 1.2816 * proj_sd, 4),
    }


def fetch_fred_series_stats(series_id: str, horizon_days: float = 30.0) -> dict | None:
    """
    Download official St. Louis Fed FRED CSV time series (free, no API key) and compute exact
    quantitative trend, YoY%, historical volatility, and k-period Normal projection band for Neon.
    """
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={urllib.parse.quote(series_id)}&cosd=2022-01-01"
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8.7.1", "Accept": "text/csv,*/*"})
    try:
        with urllib.request.urlopen(req, timeout=18) as resp:
            raw = resp.read(500_000).decode("utf-8", errors="replace")
        rows: list[tuple[str, float]] = []
        for row in csv.reader(io.StringIO(raw)):
            if len(row) < 2 or row[0].lower().startswith("observation") or row[0].upper() == "DATE":
                continue
            try:
                val = float(row[1])
                if not math.isnan(val):
                    rows.append((row[0].strip(), val))
            except ValueError:
                continue
        if len(rows) < 2:
            return None
        latest_date, latest_val = rows[-1]
        prev_date, prev_val = rows[-2]
        diffs = [rows[i][1] - rows[i - 1][1] for i in range(max(1, len(rows) - 24), len(rows))]
        yoy_pct = None
        if len(rows) >= 13:
            target_yr = f"{int(latest_date[:4]) - 1}{latest_date[4:7]}" if len(latest_date) >= 7 else ""
            prior_match = next((v for d, v in reversed(rows[:-1]) if target_yr and d.startswith(target_yr)), None)
            if prior_match and prior_match != 0:
                yoy_pct = round(((latest_val - prior_match) / abs(prior_match)) * 100.0, 3)

        mean_diff = statistics.mean(diffs) if diffs else 0.0
        std_diff = statistics.stdev(diffs) if len(diffs) >= 2 else None
        proj_band = None
        if std_diff is not None:
            try:
                d1 = datetime.fromisoformat(latest_date)
                d0 = datetime.fromisoformat(prev_date)
                step_days = max(1.0, float((d1 - d0).days))
            except Exception:
                step_days = 30.0
            k_periods = max(1, min(60, round(horizon_days / step_days)))
            proj_band = compute_normal_drift_band(latest_val, mean_diff, std_diff, k_periods)

        return {
            "source": "FRED",
            "series_id": series_id,
            "latest_date": latest_date,
            "latest_value": round(latest_val, 4),
            "prev_date": prev_date,
            "prev_value": round(prev_val, 4),
            "latest_change": round(latest_val - prev_val, 4),
            "latest_pct_change": round(((latest_val - prev_val) / abs(prev_val)) * 100.0, 3) if prev_val else None,
            "yoy_pct_change": yoy_pct,
            "recent_change_mean": round(mean_diff, 4) if diffs else None,
            "recent_change_std": round(std_diff, 4) if std_diff is not None else None,
            "projected_normal_band": proj_band,
            "last_6_points": [{"date": d, "value": round(v, 4)} for d, v in rows[-6:]],
        }
    except Exception:
        return None


def detect_yahoo_tickers(question: dict, contract: dict | None = None) -> list[str]:
    tickers: list[str] = []
    if contract:
        hint = str(contract.get("yahoo_ticker") or "").strip().upper()
        if hint and re.fullmatch(r"[\^A-Z0-9\-\.=]{1,12}", hint) and hint not in ("N/A", "NONE", "NULL"):
            tickers.append(hint)
    title_blob = (question.get("title") or "").lower()
    for rx, sym in COMMON_TICKER_HINTS:
        if re.search(rx, title_blob) and sym not in tickers:
            tickers.append(sym)
    return tickers[:2]


def fetch_yahoo_ticker_stats(ticker: str, horizon_days: float = 30.0) -> dict | None:
    """
    Fetch live 1-year daily price history from Yahoo Finance (free, no API key) and compute
    exact live price, 5d/30d/90d returns, 52w range, 60-day realized vol, and exact log-normal horizon bands.
    """
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(ticker)}?range=1y&interval=1d"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        res = (data.get("chart") or {}).get("result") or []
        if not res:
            return None
        quote = ((res[0].get("indicators") or {}).get("quote") or [{}])[0]
        closes = [float(c) for c in (quote.get("close") or []) if c is not None]
        if len(closes) < 10:
            return None
        cur = closes[-1]
        ret_5d = round(((cur / closes[-6]) - 1.0) * 100.0, 2) if len(closes) >= 6 else None
        ret_30d = round(((cur / closes[-22]) - 1.0) * 100.0, 2) if len(closes) >= 22 else None
        ret_90d = round(((cur / closes[-64]) - 1.0) * 100.0, 2) if len(closes) >= 64 else None
        tail = closes[-61:]
        log_rets = [math.log(tail[i] / tail[i - 1]) for i in range(1, len(tail)) if tail[i] > 0 and tail[i - 1] > 0]
        ann_vol = round(statistics.stdev(log_rets) * math.sqrt(252) * 100.0, 2) if len(log_rets) >= 5 else None
        return {
            "source": "YahooFinance",
            "ticker": ticker,
            "latest_price": round(cur, 4),
            "return_5d_pct": ret_5d,
            "return_30d_pct": ret_30d,
            "return_90d_pct": ret_90d,
            "high_52w": round(max(closes), 4),
            "low_52w": round(min(closes), 4),
            "realized_annual_vol_pct": ann_vol,
            "stochastic_band_over_horizon": compute_lognormal_band(cur, ann_vol, horizon_days) if ann_vol else None,
        }
    except Exception:
        return None


def fetch_google_news_rss(query: str, max_items: int = 6) -> list[dict]:
    url = f"https://news.google.com/rss/search?q={urllib.parse.quote(query)}&hl=en-US&gl=US&ceid=US:en"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
            xml_data = resp.read()
        root = ET.fromstring(xml_data)
        items = []
        for it in root.findall(".//item")[:max_items]:
            title = (it.findtext("title") or "").strip()
            pub = (it.findtext("pubDate") or "").strip()
            if title:
                items.append({"title": title, "published": pub})
        return items
    except Exception:
        return []


def _load_polymarket_cache() -> list[dict]:
    global _POLY_CACHE
    if _POLY_CACHE is not None:
        return _POLY_CACHE
    url = "https://gamma-api.polymarket.com/markets?active=true&closed=false&limit=200&order=volume24hr&ascending=false"
    req = urllib.request.Request(url, headers={"User-Agent": "CorduroyForecaster/2.0", "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
            _POLY_CACHE = json.loads(resp.read().decode("utf-8"))
    except Exception:
        _POLY_CACHE = []
    return _POLY_CACHE


def _load_kalshi_cache() -> list[dict]:
    global _KALSHI_CACHE
    if _KALSHI_CACHE is not None:
        return _KALSHI_CACHE
    url = "https://api.elections.kalshi.com/trade-api/v2/events?limit=200&status=open&with_nested_markets=true"
    req = urllib.request.Request(url, headers={"User-Agent": "CorduroyForecaster/3.0", "Accept": "application/json"})
    out = []
    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        for ev in data.get("events", []):
            ev_title = ev.get("title") or ""
            for m in ev.get("markets", []):
                if m.get("mve_collection_ticker"):
                    continue
                yes_p = None
                try:
                    yb = float(m.get("yes_bid_dollars") or 0)
                    ya = float(m.get("yes_ask_dollars") or 0)
                    lp = float(m.get("last_price_dollars") or 0)
                    if 0 < ya < 1 and yb >= 0:
                        yes_p = round((yb + ya) / 2, 4)
                    elif 0 < lp < 1:
                        yes_p = round(lp, 4)
                except ValueError:
                    pass
                if yes_p is None:
                    continue
                out.append({
                    "question": m.get("title") or ev_title,
                    "event_title": ev_title,
                    "yes_probability": yes_p,
                    "volume_24h": float(m.get("volume_24h_fp") or 0),
                    "open_interest": float(m.get("open_interest_fp") or 0),
                    "close_time": m.get("close_time") or m.get("expected_expiration_time"),
                    "ticker": m.get("ticker"),
                })
    except Exception:
        pass
    _KALSHI_CACHE = out
    return _KALSHI_CACHE


def search_polymarket_odds(keywords: list[str], max_matches: int = 3) -> list[dict]:
    if len(keywords) < 2:
        return []
    rows = _load_polymarket_cache()
    scored = []
    kw_set = set(keywords)
    for m in rows:
        q = (m.get("question") or "").strip()
        q_tokens = {t for t in re.findall(r"[a-z0-9]{3,}", q.lower()) if t not in STOP}
        overlap = len(kw_set & q_tokens)
        if overlap < 2:
            continue
        match_ratio = round(overlap / max(1, len(kw_set)), 3)
        try:
            prices = json.loads(m.get("outcomePrices") or "[]")
            yes_p = float(prices[0]) if prices else None
        except Exception:
            yes_p = None
        if yes_p is None:
            continue
        vol_24h = float(m.get("volume24hr") or 0)
        liq = float(m.get("liquidityNum") or m.get("liquidity") or 0)
        total_vol = float(m.get("volumeNum") or m.get("volume") or 0)
        scored.append((
            overlap,
            match_ratio,
            vol_24h + liq * 0.25,
            {
                "platform": "Polymarket",
                "question": q,
                "yes_probability": round(yes_p, 4),
                "volume_24h_usd": round(vol_24h, 2),
                "total_volume_usd": round(total_vol, 2),
                "liquidity_usd": round(liq, 2),
                "end_date": m.get("endDate"),
                "keyword_match_ratio": match_ratio,
            },
        ))
    scored.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
    return [x[3] for x in scored[:max_matches]]


def search_kalshi_odds(keywords: list[str], max_matches: int = 3) -> list[dict]:
    if len(keywords) < 2:
        return []
    rows = _load_kalshi_cache()
    scored = []
    kw_set = set(keywords)
    for m in rows:
        text = f"{m['question']} {m['event_title']}".lower()
        q_tokens = {t for t in re.findall(r"[a-z0-9]{3,}", text) if t not in STOP}
        overlap = len(kw_set & q_tokens)
        if overlap < 2:
            continue
        match_ratio = round(overlap / max(1, len(kw_set)), 3)
        scored.append((
            overlap,
            match_ratio,
            m["volume_24h"] + m.get("open_interest", 0) * 0.2,
            {
                "platform": "Kalshi",
                "question": m["question"],
                "yes_probability": m["yes_probability"],
                "volume_24h": round(m["volume_24h"], 2),
                "open_interest": round(m.get("open_interest", 0), 2),
                "close_time": m.get("close_time"),
                "ticker": m["ticker"],
                "keyword_match_ratio": match_ratio,
            },
        ))
    scored.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
    return [x[3] for x in scored[:max_matches]]


def search_manifold_odds(query: str, max_matches: int = 3, min_bettors: int = 10) -> list[dict]:
    params = urllib.parse.urlencode({"term": query, "limit": "8", "filter": "open", "contractType": "BINARY"})
    url = f"https://api.manifold.markets/v0/search-markets?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": "CorduroyForecaster/3.0", "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
            rows = json.loads(resp.read().decode("utf-8"))
        out = []
        for m in rows:
            if m.get("probability") is None:
                continue
            bettors = int(m.get("uniqueBettorCount") or 0)
            if bettors < min_bettors:
                continue
            out.append({
                "platform": "Manifold",
                "question": m.get("question"),
                "yes_probability": round(float(m["probability"]), 4),
                "bettors": bettors,
                "volume": round(float(m.get("volume") or 0), 2),
                "close_time": m.get("closeTime"),
            })
            if len(out) >= max_matches:
                break
        return out
    except Exception:
        return []


def market_odds_map(external_markets: list[dict]) -> dict[str, float]:
    """Build a compact {platform:question -> yes_probability} map for mid-life move detection."""
    out: dict[str, float] = {}
    for m in external_markets or []:
        p = m.get("yes_probability")
        q = (m.get("question") or "").strip()
        plat = m.get("platform") or "market"
        if q and p is not None:
            try:
                out[f"{plat}:{q[:80]}"] = round(float(p), 4)
            except (TypeError, ValueError):
                pass
    return out


def gather_evidence_dossier(
    question: dict,
    extra_queries: list[str] | None = None,
    contract: dict | None = None,
) -> dict:
    title = question.get("title", "")
    keywords = extract_keywords(title, max_words=6)
    search_str = " ".join(keywords[:5]) if keywords else title[:60]

    # 1. Fetch primary resolution-source pages concurrently (preserving HTML tables)
    source_urls = extract_primary_source_urls(question, max_urls=3)
    primary_sources = []
    if source_urls:
        with ThreadPoolExecutor(max_workers=len(source_urls)) as pool:
            for fetched in pool.map(lambda u: fetch_clean_webpage_text(u, max_chars=2800), source_urls):
                if fetched:
                    primary_sources.append(fetched)

    # 2. Fetch structured official quantitative series (FRED CSV + Yahoo Finance live volatility + stochastic bands)
    quant_series: list[dict] = []
    fred_ids = extract_fred_series_ids(question, contract=contract)
    tickers = detect_yahoo_tickers(question, contract=contract)
    h_days = _horizon_days(question)
    if fred_ids or tickers:
        with ThreadPoolExecutor(max_workers=max(1, len(fred_ids) + len(tickers))) as pool:
            futs = [pool.submit(fetch_fred_series_stats, sid, h_days) for sid in fred_ids]
            futs += [pool.submit(fetch_yahoo_ticker_stats, tk, h_days) for tk in tickers]
            for f in futs:
                res = f.result()
                if res:
                    quant_series.append(res)

    # 3. Fetch news across main query + any LLM-planned targeted follow-up queries
    queries = [search_str] + [q.strip() for q in (extra_queries or []) if q and q.strip()][:2]
    news = []
    seen_titles: set[str] = set()
    with ThreadPoolExecutor(max_workers=max(1, len(queries))) as pool:
        for batch in pool.map(lambda q: fetch_google_news_rss(q, max_items=5), queries):
            for item in batch:
                if item["title"] not in seen_titles:
                    seen_titles.add(item["title"])
                    news.append(item)

    # 4. External prediction market signals (with liquidity, volume, close date & match ratio)
    poly = search_polymarket_odds(keywords, max_matches=3)
    kalshi = search_kalshi_odds(keywords, max_matches=3)
    manifold = search_manifold_odds(search_str, max_matches=3)

    return {
        "search_queries": queries,
        "primary_sources": primary_sources,
        "quant_series": quant_series,
        "news_headlines": news[:12],
        "external_markets": poly + kalshi + manifold,
    }
