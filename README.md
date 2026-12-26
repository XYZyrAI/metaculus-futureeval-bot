# Metaculus FutureEval Forecasting Bot

Autonomous, calibrated AI forecasting bot engineered for the **Metaculus FutureEval AI Forecasting Bot Tournament** (Spring 2027 `33232` + bi-weekly MiniBench `33234`), built by [XYZyrAI](https://github.com/XYZyrAI).

> **Safety & EV notice:** Ships with **`OFFLINE_MODE=true`**, **`DRY_RUN=true`**, **`ENABLE_LIVE_SUBMIT=false`**, zero mandatory runtime dependencies (pure Python 3.11–3.13 stdlib), a hard per-run USD `SpendGuard`, and secret-redacting JSONL audit logs. Read the honest **Gate 0 EV reality check** in [`docs/OPTIONS_AND_ARCHITECTURE.md`](docs/OPTIONS_AND_ARCHITECTURE.md#global-rule-14--top-3-free--native-incumbents--ev-reality-check) (`$0`-spend MiniBench gate first — Metaculus LLM Proxy is discontinued and Fall 2026 entrants surged `4.5×` to `1,533`) before spending any money on LLM APIs.

---

## Why This Bot Exists (vs Vanilla Template)

Upstream [`Metaculus/metac-bot-template`](https://github.com/Metaculus/metac-bot-template) (`SpringTemplateBot2027`, HEAD `62ed3326`) placed `#21` in Summer 2026, while the Summer 2026 bot-maker survey (`post_46788`) showed missed questions (`r = -0.40`), poor calibration / naive extremizing (`r = -0.26`), and weak research hurt scores sharply. This implementation upgrades the pipeline with deterministic, offline-testable math and reliability controls:

- **Pure-Python stdlib API v2 client** (`https://www.metaculus.com/api`, `0` heavy runtime deps, avoids `nest_asyncio` Python 3.14 breakage)
- **Exact Metaculus distribution engine (`distributions.py`):**
  - Binary clamping `[0.001, 0.999]`
  - Fritsch-Carlson PCHIP monotonic CDF (`201`-pt numeric/date, `inbound_outcome_count + 1` discrete; verified against live discrete post `47238` `17`-pt shape)
  - Linear + log-scale (`zero_point`) + ISO date epoch handling
  - Open/closed bound mass (`>= 0.001` outside open bounds, exact `0`/`1` when closed), min step `>= 5e-5`, water-filling max PMF cap (`0.19` at 201 pts), and Student-t heavy-tail widening
  - Multiple-choice simplex normalization (`sum == 1.0`)
- **Empirical calibration engine (`calibration.py`):** base-rate log-odds anchoring (`alpha = 0.25`), conservative default extremizing (`extremize_d = 0.95`, `mc_temperature_d = 0.90` respecting the Summer 2026 `r = -0.26` warning), disagreement dampening, linear CDF pooling, horizon damping, and forecast-update hysteresis
- **Retrieval & LLM resilience:** AskNews / Exa / Tavily + keyless Keenable (`1k req/hr` shared IP) / Google News RSS / GDELT fallback with `cutoff_time` guard; OpenRouter / OpenAI / Anthropic / Gemini (+ optional `LLM_PROXY_BASE_URL` & `MockLLMProvider`), thread-safe `SpendGuard`, exponential `429/5xx` backoff+jitter, and balanced-JSON + regex parser
- **Prize-compliance & reliability:** `SKIP_ALREADY_FORECASTED=true` server-side dedup + atomic `.tmp`/`.bak` `StateStore`, mandatory private reasoning comments (`is_private: true`, `included_forecast: true`), staggered 20-min GitHub Actions cron (`7,27,47 * * * *`), and `MAX_QUESTIONS_PER_RUN=25`

---

## Architecture

```mermaid
flowchart LR
    Cron["GitHub Actions Cron\n(7,27,47 * * * *) / CLI"] --> Config["BotConfig + Safety Gates\n(OFFLINE / DRY_RUN / SpendGuard)"]
    Config --> Fetch["Metaculus API v2 Client\n(Paginated GET /api/posts/ + Dedup)"]
    Fetch --> News["News Retrieval Chain\n(AskNews / Exa / Tavily / Keenable /\nGDELT / Google News RSS / Mock)"]
    News --> Panel["Multi-Model Ensemble\n(OpenRouter / Direct / Proxy / Mock)"]
    Panel --> Cal["Calibration Engine\n(Log-Odds Anchor + d=0.95 +\nCDF Tail Widening + Hysteresis)"]
    Cal --> Dist["Distribution Validator\n(Binary / 201-pt CDF / Discrete / MC)"]
    Dist --> Gate{"ENABLE_LIVE_SUBMIT\nand !DRY_RUN?"}
    Gate -- No --> Audit["Redacted JSONL Audit Log\n+ Payload Preview"]
    Gate -- Yes --> Post["POST /api/questions/forecast/\n+ Private Comment (/comments/create/)"]
```

---

## Offline Backtest & Test Results

> **Verified offline (`$0.00` spend, `0` outbound calls, `NETWORK_BLOCKED=True`).** Benchmark fixtures are **48 deterministic offline calibrated synthetic/historical questions** (`24` binary, `12` continuous numeric incl. linear closed/open & log-scale `zero_point`, `6` discrete, `6` multiple-choice; stratified `24` train / `24` held-out test, all mock news `published_at <= cutoff_time`). **These are NOT live Metaculus tournament outcomes.**

- **Unit, Math, Adversarial & E2E Tests:** **`33 / 33` passed in `0.327s`** (`python -m unittest discover -s tests -v`) — validates exact API payload schema against `docs/template_notes.json`, binary/MC/CDF/log-scale/discrete math, NaN/Inf, inverted bounds, malformed LLM JSON, empty news, temporal cutoff leaks, `429/5xx` backoff, dedup, spend-cap abort, secret redaction, and hard socket blocking.
- **Interactive Dark-Theme Dashboard:** [`reports/backtest_dashboard.html`](reports/backtest_dashboard.html) (validated via Node check: `NODE_HTML_OK scripts=1 questions=48`)
- **Detailed Report:** [`reports/BACKTEST_REPORT.md`](reports/BACKTEST_REPORT.md)

### Exact Metaculus Baseline Score Comparison (Production Defaults: `d=0.95`, `alpha=0.25`, `mc_d=0.90`)

| Slice | Base-Rate Only | Single Raw LLM | Naive Simple Avg | **Upgraded Bot** | Delta vs Raw / Avg |
|---|---:|---:|---:|---:|---:|
| **All 48 Questions** | `+13.08` | `+7.15` | `+13.42` | **`+19.37`** | `+12.22` / `+5.95` |
| **Train Split (`n=24`)** | — | `+6.40` | `+9.34` | **`+17.29`** | `+10.89` / `+7.95` |
| **Held-Out Test (`n=24`)** | — | `+7.90` | `+17.50` | **`+21.45`** | `+13.55` / `+3.95` |
| **Numeric + Discrete (`n=18`)** | `+13.71` (`94.4%` cov) | `-5.00` (`61.1%` cov) | `+16.26` (`72.2%` cov) | **`+25.03`** (**`88.9%` cov**, CRPS **`0.1006`**) | `+30.03` / `+8.77` |
| **Binary (`n=24`)** | `+12.48` (Brier `0.2101`) | `+18.92` (`0.1878`) | `+13.39` (`0.2028`) | **`+17.62`** (`0.1941`, ECE `0.1787`) | `-1.30` / `+4.23` |
| **Multiple-Choice (`n=6`)** | `+13.64` (Brier `0.6472`) | `-3.47` (`0.6988`) | `+5.02` (`0.7001`) | **`+9.39`** (`0.6680`) | `+12.86` / `+4.37` |

### Stress Regimes (Overall All 48 Questions)

| Regime | Single Raw LLM | Naive Simple Avg | **Upgraded Bot** |
|---|---:|---:|---:|
| Standard LLM Draws | `+7.15` | `+13.42` | **`+19.37`** |
| Severe Overconfidence | `-1.96` | `+8.54` | **`+17.42`** |
| Already Well-Calibrated | `+15.61` | `+16.43` | **`+19.63`** |

> **Honest takeaway:** Gains on these offline fixtures come primarily from **preventing catastrophic numeric/discrete tail misses** (`90%` coverage `61.1% → 88.9%`, CRPS `0.1136 → 0.1006`) and **surviving overconfident regimes**. Live future performance depends heavily on research quality and model tier (`r = +0.54` frontier models, `r = +0.43` web scraping in Summer 2026 survey).

---

## Local Quickstart (Offline / Zero-Spend)

Requires **Python 3.11–3.13** (`3.12` recommended; Python `3.14` is unsupported by upstream `forecasting-tools`).

```bash
# 1. Copy placeholder env template (NEVER commit .env!)
cp .env.example .env

# 2. Run offline dry-run end-to-end (0 network calls, $0.00 spend)
PYTHONPATH=src python -m futureeval_bot --offline --dry-run

# 3. Run unit, math, adversarial & E2E tests (33/33)
python -m unittest discover -s tests -v

# 4. Re-run offline backtest & regenerate dark-theme dashboard
python scripts/run_backtest.py
python scripts/generate_dashboard.py
```

*(On Windows PowerShell, set `$env:PYTHONPATH="src"` before running `python -m futureeval_bot --offline --dry-run`, or install editable with `python -m pip install --no-deps -e .`.)*

---

## Safety Guardrails

- **Live-submit lock:** `.github/workflows/run_bot.yml` forces `OFFLINE_MODE=true` / `DRY_RUN=true` unless **both** repository variable `ENABLE_LIVE_SUBMIT=true` **and** `workflow_dispatch` `dry_run != true`.
- **Spend cap:** `SpendGuard` halts before exceeding `MAX_SPEND_USD_PER_RUN` (default `0.50` USD; pair with a hard provider key cap in OpenRouter).
- **Secret isolation:** `.env`, `.env.*`, `.upstream_template/`, `state/`, `logs/`, and `*.jsonl` are gitignored; `AuditLogger` redacts auth headers and API keys before writing.
- **Autonomous compliance:** Never manually edit/rerun live tournament forecasts; reasoning comments stay `is_private: true`.

---

## Documentation

- **[`docs/SETUP_GUIDE_YOU.md`](docs/SETUP_GUIDE_YOU.md)** — ~15-minute `$0` setup guide (primary bot account, participation form, OpenRouter, Jan 1–14 AskNews Pro window, GitHub Secrets/Variables, dry-run, MiniBench gate)
- **[`docs/COMPLIANCE_AND_RULES.md`](docs/COMPLIANCE_AND_RULES.md)** — Autonomous rules, bot labeling, commercial/solo disclosure, Ramp THB/USD + W-8BEN/W-9 eligibility, PASS/FLAG matrix
- **[`docs/OPTIONS_AND_ARCHITECTURE.md`](docs/OPTIONS_AND_ARCHITECTURE.md)** — Option recommendations (execution client, hosting, LLM/news stack), Top-3 incumbents & honest Gate 0 EV reality check
- **[`docs/SECRET_SAFETY_CHECKLIST.md`](docs/SECRET_SAFETY_CHECKLIST.md)** — Pre-push secret/PII & GitHub Actions hardening checklist
- **[`docs/GATE0_VERIFICATION.md`](docs/GATE0_VERIFICATION.md)** — Live Metaculus API v2 spec, tournament IDs, credits, payout rail & empirical field benchmarks ([`template_notes.json`](docs/template_notes.json))

---

## License

[MIT](LICENSE) — Copyright 2026 XYZyrAI.
