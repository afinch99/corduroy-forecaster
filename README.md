# Corduroy v5 — Metaculus FutureEval & MiniBench Autonomous Forecasting Bot

Autonomous AI superforecasting bot competing in **Metaculus MiniBench** (bi-weekly **\$1,000** bot tournaments) and **Spring 2027 FutureEval** (`spring-futureeval-2027`, ID `33232`, **\$50,000** cash pool).

## Architecture Overview
1. **Stage 0 — Question Contract Pre-Parser (`forecaster.py`):** Formalizes target metric, units/denominator, exact resolution deadline, subtle fine-print traps, FRED/Yahoo data identifiers, and targeted status + base-rate search queries before research begins.
2. **Stage 1 — Structured Evidence & Primary-Source Engine (`research.py`):**
   - **Table-Preserving Primary-Source Reader:** Fetches non-`metaculus.com` URLs referenced in `resolution_criteria`/`fine_print` while keeping HTML `<table>` rows intact.
   - **Official Quantitative Data Engines (free, no API key):** Downloads live St. Louis Fed **FRED CSV** time series (latest value, YoY%, MoM%, 24-period drift/volatility) and **Yahoo Finance** daily market histories (live price, returns, 60-day realized annualized volatility).
   - **External Prediction Markets:** Pulls liquidity-weighted live odds from **Polymarket, Kalshi, and Manifold** (`>=10` bettors).
3. **Stage 1.5 & 1.75 — 2-Angle Search Grounding + Neon Gap-Fill Loop (`forecaster.py`):**
   - Runs 2 concurrent Google Search Grounding passes (*Breaking status & schedules* + *Historical base rates*).
   - `gemini-4-neon:LOW` audits the dossier against the Question Contract and triggers 1 targeted follow-up search to fill concrete missing facts.
   - Hard compliance guardrails (`with_cp=false`, `metaculus.com` URL blocking, and regex scrubbing) guarantee the bot **never reads Metaculus Community Prediction**.
4. **Stage 2 & 2.5 — Parallel Frontier Council + Cross-Exam Moderator (`forecaster.py`):**
   - Runs 3 parallel personas (`gemini-4-neon:MAX` 45% *Evidence & Primary-Source Analyst*, `gemini-4-neon:HIGH` or optional `SEAT2_MODEL` 30% *Base-Rate Statistician*, `gemini-4-neon:HIGH` 25% *Adversarial Red-Teamer*).
   - If the council disagrees sharply (`>=15pp` binary/MC or `>=25%` numeric median spread), triggers a `gemini-4-neon:MAX` Chief Forecaster Moderator to adjudicate the split.
5. **Stage 3 — Calibration & Smooth Open-Bound PCHIP CDFs (`forecaster.py`):**
   - Research-aware horizon shrinkage (`scheduled_resolve_time`) + strict `[0.02, 0.98]` binary safety clipping.
   - Pure-Python Fritsch–Carlson monotone cubic Hermite interpolation (PCHIP) over 9 percentiles (`P05`–`P95`) directly honoring explicit `p_below_min` / `p_above_max` open-bound tail probabilities across linear, `zero_point` log-scaled, and `discrete` grids.
6. **Stage 4 — 24/7 GitHub Actions Automation (`.github/workflows/forecast.yml`):**
   - Polls `minibench,spring-futureeval-2027` every 15 minutes (`3,18,33,48 * * * *`) to guarantee 100% coverage of 3-hour `spot_peer` windows, with concurrency locking, `state.json` caching, and Metaculus server-side `forecaster_id` deduplication.

## Deployment (GitHub Actions)
1. Push this directory to a GitHub repository (public = unlimited free Actions minutes; private = switch cron to `7,37 * * * *` to stay under GitHub's 2,000 min/mo free cap).
2. Add **Repository Secrets** (`Settings -> Secrets and variables -> Actions`):
   - `METACULUS_TOKEN`
   - `GEMINI_API_KEY`
   - *(Optional multi-lab Seat 2)* `OPENROUTER_API_KEY` + Repository Variable `SEAT2_MODEL` (e.g., `openrouter:anthropic/claude-sonnet-4.5`)
3. Trigger **Actions -> Corduroy v5 -> Run workflow** once to confirm end-to-end execution.
