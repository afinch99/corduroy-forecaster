#!/usr/bin/env python3
"""Unit tests for Corduroy v3 PCHIP CDFs, open-bound tails, mid-life updates, market move triggers, and compliance."""
import math
import os
import unittest
from datetime import datetime, timedelta, timezone

from bot import determine_forecast_stage
from forecaster import (
    _build_context,
    _get_council_specs,
    aggregate_binary_log_odds,
    aggregate_multiple_choice,
    build_monotonic_cdf,
    detect_material_change,
    horizon_shrink_factor,
    metaculus_grid_x,
    scrub_metaculus_leaks,
    widen_percentiles,
)
from notifier import generate_forecast_pdf
from research import (
    compute_lognormal_band,
    compute_normal_drift_band,
    detect_yahoo_tickers,
    extract_fred_series_ids,
    extract_primary_source_urls,
    market_odds_map,
)


class TestCorduroyV3(unittest.TestCase):
    def test_binary_horizon_shrinkage_and_weights(self):
        now = datetime(2027, 2, 1, 12, 0, tzinfo=timezone.utc)
        s_far = horizon_shrink_factor("2027-03-15T00:00:00Z", now)
        s_near = horizon_shrink_factor("2027-02-02T00:00:00Z", now)
        self.assertLess(s_far, s_near)
        p_far = aggregate_binary_log_odds([0.85, 0.85, 0.85], shrink=s_far)
        p_near = aggregate_binary_log_odds([0.85, 0.85, 0.85], shrink=s_near)
        self.assertLess(p_far, p_near)

        # Skill weights (0.45, 0.30, 0.25) should pull toward Seat 1 compared to unweighted mean
        p_weighted = aggregate_binary_log_odds([0.85, 0.35, 0.35], shrink=1.0, weights=[0.45, 0.30, 0.25])
        p_equal = aggregate_binary_log_odds([0.85, 0.35, 0.35], shrink=1.0)
        self.assertGreater(p_weighted, p_equal)

    def test_multiple_choice_simplex_and_temperature(self):
        opts = ["Option A", "Option B", "Option C"]
        passes = [
            {"Option A": 0.70, "Option B": 0.25, "Option C": 0.05},
            {"Option A": 0.60, "Option B": 0.30, "Option C": 0.10},
            {"Option A": 0.50, "Option B": 0.50, "Option C": 0.0},
        ]
        res = aggregate_multiple_choice(opts, passes, weights=[0.45, 0.30, 0.25])
        self.assertAlmostEqual(sum(res.values()), 1.0, places=4)
        for o in opts:
            self.assertGreaterEqual(res[o], 0.005)
        self.assertGreater(res["Option A"], res["Option C"])

    def test_tail_widening_9_percentiles_and_pchip_open_bounds(self):
        raw = {5: 2.0, 10: 3.0, 20: 4.5, 35: 6.0, 50: 7.5, 65: 9.0, 80: 10.5, 90: 12.0, 95: 13.5}
        widened = widen_percentiles(raw, expansion=1.15)
        self.assertAlmostEqual(widened[50], 7.5)
        self.assertLess(widened[5], raw[5])
        self.assertGreater(widened[95], raw[95])

        grid_92 = [0.95 + i * 0.1 for i in range(92)]
        cdf = build_monotonic_cdf(
            widened,
            0.95,
            10.05,
            open_lower=True,
            open_upper=True,
            continuous_range=grid_92,
            p_below_min=0.04,
            p_above_max=0.33,
        )
        self.assertEqual(len(cdf), 92)
        self.assertAlmostEqual(cdf[0], 0.04, places=2)
        self.assertAlmostEqual(cdf[-1], 0.67, places=2)
        self.assertTrue(all(cdf[i] < cdf[i + 1] for i in range(91)))

    def test_pchip_closed_bounds_exact_endpoints(self):
        raw = {10: 20.0, 25: 35.0, 50: 50.0, 75: 65.0, 90: 80.0}
        cdf = build_monotonic_cdf(raw, 0.0, 100.0, open_lower=False, open_upper=False)
        self.assertEqual(len(cdf), 201)
        self.assertEqual(cdf[0], 0.0)
        self.assertEqual(cdf[-1], 1.0)
        self.assertTrue(all(cdf[i] < cdf[i + 1] for i in range(200)))

    def test_log_scaled_cdf_zero_point(self):
        mid_x = metaculus_grid_x(100, 1.0, 1000.0, zero_point=0.0)
        self.assertAlmostEqual(mid_x, math.sqrt(1000.0), places=2)

    def test_primary_source_url_extractor_and_leak_scrubber(self):
        q = {
            "resolution_criteria": "Resolves via https://fred.stlouisfed.org/series/CPIAUCSL and not https://www.metaculus.com/questions/999/.",
            "description": "See also https://datacentercensus.org/projects and https://example.com/chart.png.",
            "fine_print": "",
        }
        urls = extract_primary_source_urls(q)
        self.assertEqual(urls, ["https://fred.stlouisfed.org/series/CPIAUCSL", "https://datacentercensus.org/projects"])

        dirty = "- Official BLS CPI rose 2.4% YoY.\n- Metaculus community prediction is currently 64%.\n- FOMC meets Jan 27."
        clean = scrub_metaculus_leaks(dirty)
        self.assertIn("BLS CPI", clean)
        self.assertIn("FOMC", clean)
        self.assertNotIn("community prediction", clean.lower())

    def test_pre_close_and_midlife_update_stages(self):
        now = datetime(2027, 2, 10, 12, 0, tzinfo=timezone.utc)
        soon = (now + timedelta(hours=6)).isoformat()
        later = (now + timedelta(days=20)).isoformat()

        self.assertEqual(determine_forecast_stage({"scheduled_close_time": later}, None, now_utc=now), "initial")
        self.assertIsNone(determine_forecast_stage({"scheduled_close_time": later}, {"stage": "initial"}, now_utc=now))
        self.assertEqual(determine_forecast_stage({"scheduled_close_time": soon}, {"stage": "initial"}, now_utc=now), "final")
        self.assertIsNone(determine_forecast_stage({"scheduled_close_time": soon}, {"stage": "final"}, now_utc=now))

        # Mid-life cooldown (<24h), event check (48h), weekly refresh (7d), and cap (>=5 updates)
        rec_12h = {"stage": "initial", "last_forecasted_at": (now - timedelta(hours=12)).isoformat(), "update_count": 0}
        rec_48h = {"stage": "initial", "last_forecasted_at": (now - timedelta(hours=48)).isoformat(), "update_count": 1}
        rec_7d = {"stage": "initial", "last_forecasted_at": (now - timedelta(days=7)).isoformat(), "update_count": 2}
        rec_capped = {"stage": "event_update", "last_forecasted_at": (now - timedelta(days=8)).isoformat(), "update_count": 5}

        self.assertIsNone(determine_forecast_stage({"scheduled_close_time": later}, rec_12h, now_utc=now))
        self.assertEqual(determine_forecast_stage({"scheduled_close_time": later}, rec_48h, now_utc=now), "check_update")
        self.assertEqual(determine_forecast_stage({"scheduled_close_time": later}, rec_7d, now_utc=now), "periodic_update")
        self.assertIsNone(determine_forecast_stage({"scheduled_close_time": later}, rec_capped, now_utc=now))

        # 3-hour FutureEval spot_peer window:
        # - forecasted 1h ago with 2h left -> do NOT double-forecast
        # - forecasted 2h ago with 0.5h left on spot_peer -> run cheap check_update for late shocks!
        spot_close = (now + timedelta(hours=2)).isoformat()
        rec_1h = {"stage": "initial", "last_forecasted_at": (now - timedelta(hours=1)).isoformat(), "update_count": 0}
        self.assertIsNone(determine_forecast_stage({"scheduled_close_time": spot_close, "default_score_type": "spot_peer"}, rec_1h, now_utc=now))

        spot_late = (now + timedelta(minutes=30)).isoformat()
        rec_2h = {"stage": "initial", "last_forecasted_at": (now - timedelta(hours=2)).isoformat(), "update_count": 0}
        self.assertEqual(
            determine_forecast_stage({"scheduled_close_time": spot_late, "default_score_type": "spot_peer"}, rec_2h, now_utc=now),
            "check_update",
        )

    def test_fred_and_yahoo_detectors_and_multilab_seat2(self):
        q = {
            "title": "Will the S&P 500 beat CPI in Q1 2027?",
            "resolution_criteria": "See https://fred.stlouisfed.org/series/CPIAUCSL for official CPI.",
            "description": "",
            "fine_print": "",
        }
        self.assertEqual(extract_fred_series_ids(q, {"fred_series_id": "UNRATE"}), ["CPIAUCSL", "UNRATE"])
        self.assertIn("^GSPC", detect_yahoo_tickers(q, {"yahoo_ticker": "BTC-USD"}))
        self.assertIn("BTC-USD", detect_yahoo_tickers(q, {"yahoo_ticker": "BTC-USD"}))

        # Seat 2 routes to OpenRouter ONLY when both SEAT2_MODEL and OPENROUTER_API_KEY are set
        prev_env = {k: os.environ.get(k) for k in ("USE_ULTRA_CREDITS", "SEAT2_MODEL", "OPENROUTER_API_KEY")}
        try:
            os.environ["USE_ULTRA_CREDITS"] = "1"
            os.environ["SEAT2_MODEL"] = "openrouter:anthropic/claude-sonnet-4.5"
            os.environ.pop("OPENROUTER_API_KEY", None)
            self.assertEqual(_get_council_specs()[1][0], "gemini-4-neon")
            os.environ["OPENROUTER_API_KEY"] = "sk-or-test"
            self.assertEqual(_get_council_specs()[1][0], "openrouter:anthropic/claude-sonnet-4.5")
        finally:
            for k, v in prev_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_pdf_dossier_generation_all_question_types(self):
        ev = {
            "question_contract": {"target_metric": "Sample Metric", "units_and_denominator": "units/day", "resolution_deadline": "2027-01-25", "resolution_traps": ["Check open upper bound"]},
            "quant_series": [{"source": "FRED", "series_id": "CPIAUCSL", "latest_date": "2026-11-01", "latest_value": 337.2, "yoy_pct_change": 3.7, "recent_change_std": 0.84}],
            "external_markets": [{"platform": "Polymarket", "question": "Test market?", "yes_probability": 0.64, "volume_24h_usd": 50000}],
            "google_search_brief": "- Fact 1\n- Fact 2",
            "gap_fill_brief": "Gaps targeted: Q1\n- Verified answer.",
        }
        # 1. Binary PDF
        pdf_bin = generate_forecast_pdf(
            {"question_id": 1, "post_id": 1, "title": "Binary Test?", "type": "binary", "tournament": "minibench"},
            ev,
            {"type": "binary", "probability": 0.68, "shrink": 0.93, "passes": [{"role": "Analyst", "model": "gemini-4-neon:MAX", "probability": 0.72, "rationale": "Strong evidence."}], "comment": "Test"},
        )
        self.assertTrue(pdf_bin.startswith(b"%PDF") and len(pdf_bin) > 5000)

        # 2. Multiple-choice PDF
        pdf_mc = generate_forecast_pdf(
            {"question_id": 2, "post_id": 2, "title": "MC Test?", "type": "multiple_choice", "tournament": "minibench"},
            ev,
            {"type": "multiple_choice", "probabilities": {"A": 0.6, "B": 0.3, "C": 0.1}, "rationales": [("Analyst", "A leads.")], "comment": "Test"},
        )
        self.assertTrue(pdf_mc.startswith(b"%PDF") and len(pdf_mc) > 5000)

        # 3. Discrete PCHIP PDF
        grid = [0.95 + i * 0.1 for i in range(92)]
        pcts = {5: 2.1, 10: 3.1, 20: 5.2, 35: 6.8, 50: 8.5, 65: 10.1, 80: 12.3, 90: 15.0, 95: 17.8}
        cdf = build_monotonic_cdf(pcts, 0.95, 10.05, open_lower=True, open_upper=True, continuous_range=grid, p_below_min=0.02, p_above_max=0.34)
        pdf_num = generate_forecast_pdf(
            {"question_id": 3, "post_id": 3, "title": "Discrete Test?", "type": "discrete", "tournament": "spring-futureeval-2027"},
            ev,
            {"type": "discrete", "percentiles": pcts, "p_below_min": 0.02, "p_above_max": 0.34, "cdf": cdf, "grid_xs": grid, "rationales": [("Analyst", "Anchored on 245.")], "comment": "Test"},
        )
        self.assertTrue(pdf_num.startswith(b"%PDF") and len(pdf_num) > 5000)

    def test_stochastic_quantile_bands(self):
        ln = compute_lognormal_band(100.0, 20.0, 365.0)
        self.assertLess(ln["p10"], ln["p25"])
        self.assertAlmostEqual(ln["p50"], 100.0)
        self.assertLess(ln["p75"], ln["p90"])
        self.assertAlmostEqual(ln["p90"], 100.0 * math.exp(1.2816 * 0.20), places=2)

        nb = compute_normal_drift_band(300.0, 1.0, 2.0, 4)
        self.assertAlmostEqual(nb["p50"], 304.0)
        self.assertAlmostEqual(nb["p90"], 304.0 + 1.2816 * 4.0, places=2)

    def test_deterministic_external_market_move_detector(self):
        prev_markets = [{"platform": "Polymarket", "question": "Fed cuts in March 2027?", "yes_probability": 0.30}]
        new_markets = [{"platform": "Polymarket", "question": "Fed cuts in March 2027?", "yes_probability": 0.44}]
        prev_rec = {"last_market_odds": market_odds_map(prev_markets), "last_forecasted_at": "2027-02-01T00:00:00Z"}
        should_up, reason = detect_material_change(
            {"title": "Will the Fed cut in March 2027?"},
            prev_rec,
            {"external_markets": new_markets, "news_headlines": [], "primary_sources": []},
        )
        self.assertTrue(should_up)
        self.assertIn("moved", reason.lower())

    def test_research_aware_shrinkage_and_clipping(self):
        now = datetime(2027, 2, 1, 12, 0, tzinfo=timezone.utc)
        target = "2027-04-01T00:00:00Z"
        s_blind = horizon_shrink_factor(target, now, has_strong_research=False)
        s_researched = horizon_shrink_factor(target, now, has_strong_research=True)
        self.assertLess(s_blind, s_researched)
        # Strict [0.02, 0.98] safety clipping even if all seats say 0.995
        self.assertEqual(aggregate_binary_log_odds([0.995, 0.995, 0.995], shrink=1.0), 0.98)
        self.assertEqual(aggregate_binary_log_odds([0.005, 0.005, 0.005], shrink=1.0), 0.02)

    def test_context_includes_question_contract_and_gap_fill(self):
        ctx = _build_context(
            {"title": "Test Q", "type": "binary"},
            {
                "question_contract": {"target_metric": "CPI YoY", "resolution_traps": ["Preliminary vs revised"]},
                "google_search_brief": "Current CPI is 2.4%",
                "gap_fill_brief": "Gaps targeted: Exact release date\n- BLS releases Jan 14, 2027.",
                "primary_sources": [],
                "news_headlines": [],
                "external_markets": [],
            },
        )
        self.assertIn("Formal Question Contract", ctx)
        self.assertIn("Preliminary vs revised", ctx)
        self.assertIn("Targeted Gap-Fill Follow-Up Research", ctx)
        self.assertIn("BLS releases Jan 14, 2027", ctx)


if __name__ == "__main__":
    unittest.main()
