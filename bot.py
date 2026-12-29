#!/usr/bin/env python3
"""
Corduroy v2 CLI Runner for Metaculus FutureEval ($50,000 Spring 2027).
Features:
  - 2-stage agentic research (LLM query planning + primary resolution-source page fetching + external markets)
  - Dynamic pre-close re-forecasting (<18 hours before scheduled_close_time) to beat Day-1 static bots
  - Full support for binary, multiple_choice, numeric, and discrete Metaculus questions
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from forecaster import (
    detect_material_change,
    extract_question_contract,
    fetch_grounded_web_brief,
    forecast_question,
    plan_search_queries,
    run_research_gap_fill,
)
from metaculus_client import MetaculusClient
from notifier import send_forecast_email
from research import gather_evidence_dossier, market_odds_map

STATE_FILE = Path(__file__).parent / "state.json"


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


def load_state() -> dict[str, dict]:
    if not STATE_FILE.exists():
        return {}
    try:
        return json.loads(STATE_FILE.read_text())
    except Exception:
        return {}


def save_state(state: dict[str, dict]) -> None:
    STATE_FILE.write_text(json.dumps(state, indent=2))


def determine_forecast_stage(
    question: dict,
    prev_record: dict | None,
    force: bool = False,
    now_utc: datetime | None = None,
) -> str | None:
    """
    Decide what action to take for this question:
      - 'forced':          --force / --dry-run override
      - 'initial':         never forecasted before
      - 'final':           previously forecasted, now within 0.25..18h of close (and no final pass yet)
      - 'periodic_update': >= 6 days since last forecast (regular mid-life refresh, capped at 5 updates)
      - 'check_update':    24h..144h since last forecast (run cheap $0.0003 news/market move detector first!)
      - None:              skip (already up to date)
    """
    if force:
        return "forced"
    if not prev_record:
        return "initial"
    if prev_record.get("stage") == "final":
        return None

    now = now_utc or datetime.now(timezone.utc)
    last_iso = prev_record.get("last_forecasted_at")
    hours_since: float | None = None
    if last_iso:
        try:
            last_dt = datetime.fromisoformat(last_iso.replace("Z", "+00:00"))
            hours_since = (now - last_dt).total_seconds() / 3600.0
        except Exception:
            hours_since = None

    close_iso = question.get("scheduled_close_time")
    if close_iso:
        try:
            close_dt = datetime.fromisoformat(close_iso.replace("Z", "+00:00"))
            hours_left = (close_dt - now).total_seconds() / 3600.0
            # Long-horizon question entering its final 18h window (>=12h since last forecast)
            if 0.25 <= hours_left <= 18.0 and (hours_since is None or hours_since >= 12.0):
                return "final"
            # 3-hour spot_peer question: if forecasted >=1.5h ago and 15-45 min remain, run a cheap $0.0003
            # breaking-news/market-move check (only escalates to full council if a real shock occurred!)
            if (
                question.get("default_score_type") == "spot_peer"
                and 0.25 <= hours_left <= 0.75
                and hours_since is not None
                and hours_since >= 1.5
                and int(prev_record.get("update_count", 0)) == 0
            ):
                return "check_update"
        except Exception:
            pass

    if hours_since is None:
        return None
    update_count = int(prev_record.get("update_count", 0))
    if update_count >= 5 or hours_since < 24.0:
        return None
    if hours_since >= 144.0:
        return "periodic_update"
    return "check_update"


def main() -> None:
    load_dotenv()
    ap = argparse.ArgumentParser(description="Corduroy v2 Metaculus FutureEval Superforecaster Bot")
    ap.add_argument(
        "--tournament",
        default=os.environ.get("METACULUS_TOURNAMENTS", os.environ.get("METACULUS_TOURNAMENT", "minibench,spring-futureeval-2027")),
        help="Comma-separated Metaculus tournament slugs or IDs (default: minibench,spring-futureeval-2027)",
    )
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--dry-run", action="store_true", help="Run full pipeline without submitting to Metaculus")
    ap.add_argument("--evidence-only", action="store_true", help="Fetch evidence + primary sources only")
    ap.add_argument("--force", action="store_true", help="Force re-forecast even if already in state.json")
    args = ap.parse_args()

    token = os.environ.get("METACULUS_TOKEN")
    client = MetaculusClient(token=token)
    state = load_state()

    tournaments = [t.strip() for t in args.tournament.split(",") if t.strip()]
    questions: list[dict] = []
    seen_qids: set[int] = set()
    server_forecasted_qids: set[int] = set()
    for t_slug in tournaments:
        try:
            batch = client.list_open_questions(t_slug, limit=args.limit)
        except Exception as e:
            print(f"[warn] Failed to list open questions for '{t_slug}': {e}")
            continue
        print(f"Found {len(batch)} open forecastable questions in tournament '{t_slug}'.")
        if batch and token:
            server_forecasted_qids |= client.list_already_forecasted_qids(t_slug)
        for q in batch:
            if q["question_id"] not in seen_qids:
                seen_qids.add(q["question_id"])
                q["tournament"] = t_slug
                questions.append(q)

    for q in questions:
        qid_str = str(q["question_id"])
        prev_rec = state.get(qid_str)
        # Server-side dedupe safety net if GitHub Actions cache was cleared/cold
        if prev_rec is None and q["question_id"] in server_forecasted_qids and not (args.force or args.dry_run or args.evidence_only):
            print(f"  [skip already forecasted on Metaculus] #{qid_str} {q['title'][:70]}")
            state[qid_str] = {
                "title": q["title"],
                "type": q["type"],
                "stage": "initial",
                "update_count": 0,
                "last_forecasted_at": datetime.now(timezone.utc).isoformat(),
            }
            save_state(state)
            continue
        stage = determine_forecast_stage(q, prev_rec, force=(args.force or args.dry_run or args.evidence_only))
        if stage is None:
            print(f"  [skip up-to-date] #{qid_str} {q['title'][:70]}")
            continue

        print(f"\n=== [{q['type']} | stage={stage}] #{qid_str}: {q['title']} ===")
        contract = {} if (args.evidence_only or stage == "check_update") else extract_question_contract(q)
        if contract:
            print(f"  Contract metric: {contract.get('target_metric', '')[:90]} | Traps: {len(contract.get('resolution_traps') or [])}")
        extra_queries = [] if (args.evidence_only or stage == "check_update") else plan_search_queries(q, contract=contract)
        evidence = gather_evidence_dossier(q, extra_queries=extra_queries, contract=contract)

        if stage == "check_update" and prev_rec:
            should_update, reason = detect_material_change(q, prev_rec, evidence)
            if not should_update:
                print(f"  [skip no material change] {reason}")
                continue
            print(f"  [MATERIAL CHANGE DETECTED -> re-forecasting!] {reason}")
            stage = "event_update"
            contract = extract_question_contract(q)
            extra_queries = plan_search_queries(q, contract=contract)
            evidence = gather_evidence_dossier(q, extra_queries=extra_queries, contract=contract)

        if contract:
            evidence["question_contract"] = contract
        if not args.evidence_only:
            evidence["google_search_brief"] = fetch_grounded_web_brief(q, contract=contract)
            evidence["gap_fill_brief"] = run_research_gap_fill(q, evidence, contract=contract)
        print(
            f"  Primary sources: {len(evidence['primary_sources'])} | "
            f"Quant series: {len(evidence.get('quant_series') or [])} | "
            f"3-Angle Search: {len(evidence.get('google_search_brief', ''))} chars | "
            f"Gap-Fill: {len(evidence.get('gap_fill_brief', ''))} chars | "
            f"News: {len(evidence['news_headlines'])} | "
            f"External markets: {len(evidence['external_markets'])}"
        )
        for qs in evidence.get("quant_series") or []:
            print(f"    -> [{qs['source']}] {qs.get('series_id') or qs.get('ticker')} latest={qs.get('latest_value') or qs.get('latest_price')}")
        for ps in evidence["primary_sources"]:
            print(f"    -> [Primary Source] {ps['url']} ({len(ps['excerpt'])} chars)")
        for em in evidence["external_markets"][:2]:
            print(f"    -> [{em['platform']}] p={em['yes_probability']} | {em['question']}")

        if args.evidence_only:
            continue

        res = forecast_question(q, evidence)
        print(res["comment"])

        if not args.dry_run:
            qid = q["question_id"]
            if res["type"] == "binary":
                client.submit_binary(qid, res["probability"])
            elif res["type"] == "multiple_choice":
                client.submit_multiple_choice(qid, res["probabilities"])
            elif res["type"] in ("numeric", "discrete"):
                client.submit_numeric_cdf(qid, res["cdf"])
            client.post_comment(q["post_id"], res["comment"])
            prev_updates = int((prev_rec or {}).get("update_count", 0))
            state[qid_str] = {
                "title": q["title"],
                "type": q["type"],
                "stage": stage,
                "update_count": prev_updates + (1 if stage in ("event_update", "periodic_update") else 0),
                "last_forecasted_at": datetime.now(timezone.utc).isoformat(),
                "last_summary": res["comment"][:600],
                "last_market_odds": market_odds_map(evidence.get("external_markets") or []),
            }
            save_state(state)
            print(f"  -> Submitted ({stage}) forecast + reasoning comment to Metaculus!")
            try:
                send_forecast_email(q, evidence, res, stage=stage)
            except Exception as e:
                print(f"  -> [warn] Email notification failed (forecast still submitted): {e}")
        else:
            print("  -> [DRY RUN] Validated payload; not submitted.")


if __name__ == "__main__":
    main()
