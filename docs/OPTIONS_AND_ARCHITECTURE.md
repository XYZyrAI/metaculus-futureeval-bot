# Architecture, Hosting & LLM Option Recommendations

> **Standard:** Follows the **Option Recommendation & Pros/Cons Standard** (recommended pick first, side-by-side comparison, detailed pros & cons for every option, clear tie-breaker) plus **Global Rule #14 Top-3 Incumbents & EV Reality Check** verified live Dec 27, 2026 (`docs/GATE0_VERIFICATION.md`).

---

## Executive Summary (Locked Defaults)

| Decision | Recommended Default | Monthly Cost | `[YOU]` Setup Time |
|---|---|---:|---:|
| **1. Execution Client** | **Option A — Native Python HTTP Client (`src/futureeval_bot/`)** | `$0` | `0 min` (built in repo) |
| **2. Hosting / Scheduler** | **Option A — GitHub Actions 20-Min Cron (`7,27,47 * * * *`)** *(public repo after secret audit!)* | `$0/mo` | `~4 min` |
| **3. LLM & News Stack** | **Option A — OpenRouter (`$0` free tier first; credits only if top-5% earned) + Free Search (`Keenable` / `GDELT` / `RSS`, plus `AskNews` free Pro if won Jan 1–14)** | `$0/mo` *(test gate)*; cap `$5–$10` only post-MiniBench | `~4–6 min` |

> **Honest Verdict (Post-Gate 0):** Treat this as a **low-priority, `$0`-spend MiniBench-gate R&D experiment**, **NOT** a `$111.95/hr` cash-flow engine. See the **Rule #14 EV Reality Check** at the bottom before spending a dollar on frontier LLM calls.

---

## Decision 1: Execution Client Architecture

### Recommended Pick: **Option A — Native Python HTTP Client (`src/futureeval_bot/`)**

Build directly against Metaculus's verified API v2 (`https://www.metaculus.com/api`, `Authorization: Token <METACULUS_TOKEN>`) using clean, minimal Python modules instead of wrapping `forecasting-tools==0.3.8`.

**Why this wins right now:**
1. **Exact scoring-critical control:** FutureEval awards `take = max(total_spot_peer_score, 0)^2` on log-based proper scores — meaning missing questions (`r = -0.40` in Summer 2026 survey) or invalid/overconfident CDFs crush payout equity. Native code guarantees exact standardization (`201`-pt numeric / `inbound_outcome_count + 1` discrete, `>= 5e-5` step, `0.001` open-bound tail mass, `0.19` max PMF wiggle-room cap), clean private-comment posting, and tunable conservative extremizing (`d` near `1.0` — critical given Summer 2026 survey found naive extremizing correlated **`r = -0.26`**!).
2. **Zero dependency bloat & Python safety:** Upstream `forecasting-tools==0.3.8` pulls heavy dependencies and breaks on Python 3.14 (`nest_asyncio`). Our native client runs fast offline on Python 3.12 with deterministic unit/adversarial tests.
3. **Built-in risk & spend guardrails:** First-class `OFFLINE_MODE`, `DRY_RUN`, `SpendGuard`, atomic `.tmp` + rename state dedup, and secret-redacting JSONL audit logs.

### Side-by-Side Differences

| Criterion | **Option A: Native Python HTTP Client** *(Recommended)* | Option B: `forecasting-tools` Wrapper (`main.py`) | Option C: Hybrid (`forecasting-tools` API + Custom Math) |
|---|---|---|---|
| **Monthly Cost** | `$0` | `$0` | `$0` |
| **`[YOU]` Setup Effort & Time** | `0 min` extra | `0 min` extra (fork upstream template) | `0 min` extra |
| **Ongoing Maintenance** | Medium — track Metaculus API v2 changes in `metaculus_client.py` (small surface: 4 endpoints) | Low — upstream bumps `forecasting-tools` | High — breaks on **both** API changes and `forecasting-tools` refactors |
| **Performance / Technical Fit** | Best — exact CDF bounds, tunable calibration, SpendGuard, retries, strict offline tests | Fair — upstream `main.py` notes ~1 bug/season affecting 1–2% of Qs; placed #21 Summer 2026 | Good math, fragile glue |
| **Switching Cost Later** | Low — single adapter module (`metaculus_client.py`) | Medium — requires refactoring out of `ForecastBot` hooks | Medium — still requires rewriting HTTP layer later |

### Detailed Pros & Cons

#### Option A: Native Python HTTP Client *(Recommended)*
- **Pros:**
  - Full control over CDF standardization, log-scale `zero_point`, discrete `inbound_outcome_count`, MC simplex normalization, and tunable `d` / `alpha` (vital given survey `r = -0.26` warning on naive extremizing).
  - Fast, deterministic CI/backtests with hard socket/urllib blocking (`0` network leaks, `0` heavy downloads).
  - Transparent payload previews in `dry_run=true` before live submission.
  - Enforces mandatory private reasoning comments (`is_private: true`, `included_forecast: true`) and server-side dedup (`my_forecasts.latest.forecast_values is not None`).
- **Cons / Trade-offs:**
  - We maintain API v2 adapter code manually when Metaculus alters payload schemas or adds question types (e.g., conditional/group Qs; `date` Qs must also be explicitly included in `forecast_type`).
  - Does not directly invoke `metaculus-bot-review` via `ForecastBot` subclasses (though `bot-review` reads Metaculus comments directly, so it still works independently if reasoning comments follow clear markdown!).
  - `[YOU]` prerequisite: none beyond GitHub repo + secrets.

#### Option B: Metaculus `forecasting-tools` Wrapper (`main.py`)
- **Pros:**
  - Fastest zero-code start (fork `Metaculus/metac-bot-template`, add secrets, enable Actions).
  - Placed **#21 overall** in Summer 2026 with `SpringTemplateBot2027` (`FallTemplateBot2026` clone) + frontier model + AskNews.
  - Ships ready-made integrations (`Keenable`, `bot-review`, `LightningRod`).
- **Cons / Trade-offs:**
  - Zero differentiation vs hundreds of forks running the exact same prompt & logic (`Fall 2026` surged to `1,533` forecasters).
  - Upstream docstring warns of ~1 mentionable bug per season (`1–2%` of Qs) and `nest_asyncio` incompatibility on Python 3.14.
  - Harder to enforce strict offline network blocking, `SpendGuard` caps, and custom dispersion-aware calibration.
  - `[YOU]` prerequisite: fork template repo and pull upstream syncs manually.

#### Option C: Hybrid (`forecasting-tools` Client + Custom Calibration Modules)
- **Pros:**
  - Reuses upstream API parsing helpers while swapping in custom math modules.
- **Cons / Trade-offs:**
  - Highest ongoing breakage risk (coupled to both external API and internal wrapper signatures).
  - Inherits heavy dependency graph and `nest_asyncio` quirks without simplifying tests.
  - `[YOU]` prerequisite: none beyond Option A/B, though maintenance takes extra founder time.

### Tie-Breaker & Next Step
**Choose Option B instead if** you prefer zero custom code maintenance and only want to benchmark a vanilla fork during MiniBench, **or** if Metaculus adds heavily weighted group/conditional question types before we add them to `metaculus_client.py`.
**Next action:** Lock **Option A** aligned verbatim to `docs/template_notes.json` (`HEAD 62ed3326`).

---

## Decision 2: Hosting & Scheduler

### Recommended Pick: **Option A — GitHub Actions 20-Min Cron (`7,27,47 * * * *`) on a Public Secret-Audited Repo**

Run on GitHub-hosted Ubuntu runners using upstream's exact staggered **20-minute cron** (`7,27,47 * * * *`) with `concurrency: cancel-in-progress: false` and `timeout-minutes: 15`.

**Why this wins right now:**
1. **Missing questions kills scores (`r = -0.40`):** Live Gate 0 confirmed MiniBench questions open at random hours for only **3 hours** (`<= 5` concurrent, rarely `~10`). A 20-minute cron gives ~9 poll attempts per question — hourly polling cuts safety margin dramatically during Actions lag spikes.
2. **True `$0/mo` with zero server ops:** GitHub Actions is **unlimited & free** on **public** repos (MIT open-source repo, zero secrets, solo founder already secret-audited via `SECRET_SAFETY_CHECKLIST.md`).
3. **Zero SSH/VPS overhead or credit card risk:** Built-in encrypted Secrets, `workflow_dispatch` manual dry-run, artifact audit logs, and one-click disable.

> **Private-Repo Minute Trap:** GitHub Free caps **private** repos at **2,000 Actions min/month**. A `20-min` cron triggers `~2,160 runs/month` — exceeding the cap even at `1 min/run`! Keep the repo **private only during initial dry-run**, then flip **public** (after passing `SECRET_SAFETY_CHECKLIST.md`) **or** move to Option B (VPS) if keeping strategy strictly private.

### Side-by-Side Differences

| Criterion | **Option A: GitHub Actions 20-Min Cron (Public Repo)** *(Recommended)* | Option B: Oracle Always Free / Hetzner `$4–$6/mo` VPS | Option C: Railway Cron Worker |
|---|---|---|---|
| **Monthly Cost** | **`$0/mo`** (public = unlimited; private = 2,000 min/mo cap!) | `$0/mo` (Oracle Free ARM, if capacity available) or `~$4–$6/mo` (Hetzner) | `~$1–$5/mo` Hobby usage *(must isolate from LaserCore workspace!)* |
| **`[YOU]` Setup Effort & Time** | `~4 min` (create repo, add Secrets, enable Actions) | `~20–30 min` (card/KYC, SSH hardening, systemd timer, `.env`) | `~10–15 min` (new isolated account, card, env vars, cron) |
| **Ongoing Maintenance** | Near-zero *(note: GH disables cron after 60d of 0 commits — push/keepalive once/season)* | Medium (OS patching, disk/log rotation, dead-timer alerts) | Low (container rebuilds, watch usage meter) |
| **Performance / Technical Fit** | Good — occasional 5–15 min cron jitter still leaves ~6–8 tries per 3-hr MiniBench window; stateless disk requires API dedup | Best — exact timing, persistent local JSON/SQLite cache, **private IP preserved** | Good — exact timing, ephemeral disk unless volume added |
| **Switching Cost Later** | Trivial — identical CLI (`python -m futureeval_bot.cli`) runs anywhere | Low — copy systemd unit | Low — Docker/CLI portability |

### Detailed Pros & Cons

#### Option A: GitHub Actions 20-Min Cron *(Recommended)*
- **Pros:**
  - `$0/mo` unlimited minutes on public repo; matches Metaculus's official template cadence (`7,27,47 * * * *`).
  - Zero infrastructure patching, zero credit cards, native Secrets encryption, and clean `XYZyrAI` isolation.
  - Built-in artifact retention and instant manual `workflow_dispatch` dry-runs.
- **Cons / Trade-offs:**
  - **Public visibility** exposes prompt/calibration IP if flipped public (remember: solo/hobbyists are *not* required by Metaculus to open-source!).
  - **Private repo cap (`2,000 min/mo`)** breaks 20-min polling at ~1 min/run unless kept public or moved to VPS.
  - Actions cron lags 5–15 min under peak load and auto-pauses after 60 days without repo activity.
  - `[YOU]` prerequisite: GitHub repo + Secrets + running `SECRET_SAFETY_CHECKLIST.md` before going public.

#### Option B: Oracle Always Free / Hetzner `$4–$6/mo` VPS
- **Pros:**
  - Keeps strategy **100% private** (solo founders may keep IP private per Spring 2027 rules!) while still polling every 15–20 minutes reliably.
  - Persistent disk for full forecast history, news caches, and calibration diagnostics.
  - Zero cron jitter and zero 60-day auto-disable risk.
- **Cons / Trade-offs:**
  - `$4–$6/mo` fixed drag hurts net EV when Base gross EV is only `~$25–$120/mo` (`$0/mo` Bear!). Oracle Always Free requires card + risks capacity/reclamation.
  - Ongoing Linux security patching and uptime monitoring fall on `[YOU]`.
  - `[YOU]` prerequisite: VPS account, payment card, SSH/firewall setup (~20–30 min).

#### Option C: Railway Cron Worker
- **Pros:**
  - Managed logs and reliable scheduling without SSH ops.
- **Cons / Trade-offs:**
  - Paid Hobby usage (`~$1–$5/mo`) with zero EV advantage over free GitHub Actions; **cannot** reuse LaserCore's Railway account (Account Isolation).
  - Ephemeral disk unless paying extra for a Volume.
  - `[YOU]` prerequisite: new isolated Railway account + card (~10–15 min).

### Tie-Breaker & Next Step
**Choose Option B (VPS) instead if** you later develop genuine proprietary alpha (top-5% MiniBench finish) and want to keep the codebase **private** while maintaining reliable 15–20 min polling without hitting GitHub Free's 2,000 min/mo cap.
**Next action:** Start **private** on Option A for dry-run verification; flip **public** (zero secrets!) before live `minibench` 20-min polling.

---

## Decision 3: LLM & Research / News Stack

### Recommended Pick: **Option A — OpenRouter (`$0` Free Tier Gate First) + Free Search Chain (`Keenable` + `GDELT` + `RSS`, plus `AskNews` Free Pro if Won Jan 1–14)**

> **CRITICAL GATE 0 UPDATE:** The **Metaculus LLM Proxy is discontinued** (verbatim in `bot_helpers.py`). Upfront OpenRouter credits are **NOT** guaranteed — donated credits (OpenAI/Anthropic/Google only) require **top 5% MiniBench or prior-season top 5%**.

Use a single **`OPENROUTER_API_KEY`** starting on free-tier models (`$0` spend) paired with free **Keenable** (`1k req/hr` keyless; `100k/mo` free keyed) + `$0` **GDELT / Google News RSS**, and apply for **AskNews free Pro (`75` slots FCFS, Jan 1–14, 2027)** immediately! Only unlock capped paid frontier spend (`$5–$10+`) **after** passing MiniBench proof-of-edge.

**Why this wins right now:**
1. **Honest `$0` risk-gating:** With Bear EV = `$0/mo` (~75–85% on free models) and Base gross EV = `$25–$120/mo`, burning `$50–$150/mo` on frontier APIs Day 1 virtually guarantees **negative net EV**.
2. **One key, multi-model ensemble ready:** Summer 2026 survey (`post_46788`) showed **multi-model ensembles correlate `r = +0.33`** and **web scraping `r = +0.43`** (`q=0.026`), whereas **AskNews alone was only `r = +0.08`**. OpenRouter routes across diverse model families from one key/cap dashboard.
3. **Hard defense-in-depth cap:** OpenRouter per-key spend limit + bot `SpendGuard` (`MAX_SPEND_USD_PER_RUN`) guarantee zero surprise bills.

### Side-by-Side Differences

| Criterion | **Option A: OpenRouter (`$0` Gate → Capped) + Free Search / AskNews Slot** *(Recommended)* | Option B: Direct Frontier Partner Keys (OpenAI + Anthropic + Gemini Direct) | Option C: Full Frontier Paid Stack + Paid Search (`$0.10–$3/Q`) |
|---|---|---|---|
| **Monthly Cost** | **`$0/mo`** (free-tier gate); `$5–$15/mo` only if promoted post-MiniBench | `$0` only if unused trial/promo credits exist; else `~$10–$40+/mo` across 3 accounts | **`$33–$990+/season`** (`~$8–$250+/mo` — survey avg!) |
| **`[YOU]` Setup Effort & Time** | `~4–6 min` (OpenRouter key + optional Keenable key + Jan 1–14 AskNews email w/ verified LinkedIn) | `~12–15 min` (3 separate dev accounts, 3 cards, 3 rate caps) | `~10–15 min` (OpenRouter + search APIs + cards) |
| **Ongoing Maintenance** | Low — 1 LLM key, automatic news fallback | Medium — 3 separate billing/quota alerts | Low-Medium — close cost monitoring required |
| **Performance / Technical Fit** | Best EV/risk — safe `$0` proving run; note free-tier models rarely beat frontier top-10 (`r = +0.54` frontier gap!) | Strong if free vendor credits exist; slightly less routing flexibility | Highest raw score ceiling (`laertes`/`futuresearch` tier), **negative net EV risk** unless top-5% |
| **Switching Cost Later** | Trivial — swap env vars (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, etc.) | Trivial | Trivial |

### Detailed Pros & Cons

#### Option A: OpenRouter (`$0` Gate First) + Free Search (`Keenable` / `GDELT` / `RSS` + AskNews Slot) *(Recommended)*
- **Pros:**
  - True `$0` test gate before risking API capital against a `1,533`-forecaster field.
  - Captures **free Keenable (`100k req/mo` keyed)** + **AskNews Pro (`4 mo` free if claimed Jan 1–14)** + `$0` `GDELT`/`RSS` fallback.
  - Ready to plug in **Metaculus donated OpenRouter credits** immediately if top-5% MiniBench is achieved (no code rewrite).
- **Cons / Trade-offs:**
  - **Honest ceiling limitation:** Summer 2026 survey (`post_46788`) shows **frontier supporting models (`r = +0.54`)** and **higher cost/question (`r = +0.51`)** strongly drive top scores. Free-tier LLMs likely land near field median (`-0.39` → `$0`), so Option A is strictly a **pipeline reliability & MiniBench calibration gate**, not expected to win Top-5 on its own!
  - AskNews free Pro is **FCFS (`75` slots)** and requires a **LinkedIn profile with verified identity badge**.
  - `[YOU]` prerequisite: OpenRouter account/key, optional free Keenable key, optional Jan 1–14 AskNews email.

#### Option B: Direct Provider Keys (OpenAI + Anthropic + Google Gemini)
- **Pros:**
  - Zero OpenRouter fee/markup; direct prompt caching and vendor-native search tools.
  - Optimal **only** if `[YOU]` already holds unused promotional/free credits (e.g., Google AI Studio free tier / existing OpenAI/Anthropic credit balance).
- **Cons / Trade-offs:**
  - 3 separate accounts, billing dashboards, and rate-limit rules to manage.
  - Risk of accidental charges if vendor billing uses auto-reload instead of hard prepaid caps.
  - `[YOU]` prerequisite: 3 developer accounts + API keys (~12–15 min).

#### Option C: Paid Frontier Full-Stack + Deep Web Scraping / Search
- **Pros:**
  - Only realistic path to compete directly for **Top-10 (`14.08–18.70` avg spot peer)** — Summer 2026 #24 `metac-claude-opus-4-8-high+asknews` scored `10.74`.
  - Note: Summer 2026 survey showed **web scraping (`r = +0.43`)** beat Exa (`r = -0.22`), Perplexity (`r = -0.11`), and AskNews alone (`r = +0.08`).
- **Cons / Trade-offs:**
  - High negative-EV risk on a 4.5× surged field (`1,533` API forecasters in Fall 2026, 8–11 mo Ramp payout lag!). Spending `$300–$900/season` with median payout `$0` loses money fast.
  - `[YOU]` prerequisite: prepaid frontier LLM budget + scraping/search billing.

### Tie-Breaker & Next Step
**Choose Option B instead if** you already hold unused free/promotional credits on OpenAI, Anthropic, or Google AI Studio. **Promote to Option C ONLY IF** the bot proves reliability (`0` missed Qs!) and top-10% calibration on MiniBench, **or** unlocks Metaculus's donated top-5% OpenRouter credits.
**Next action:** Lock **Option A** with `MAX_SPEND_USD_PER_RUN=0.25` (and `$0` offline dry-run default), and note the **Jan 1–14, 2027 AskNews Pro window**.

---

## Global Rule #14 — Top-3 Free / Native Incumbents & EV Reality Check

### Top-3 Free / Native Incumbents (Verified Dec 27, 2026)

1. **[`Metaculus/metac-bot-template`](https://github.com/Metaculus/metac-bot-template) (`SpringTemplateBot2027`)** — Free official fork + 30-min tutorial + GitHub Actions workflow. Placed **#21 overall in Summer 2026**; Metaculus's reference frontier bot (`metac-claude-opus-4-8-high+asknews`) scored **`10.74` avg spot peer** (`#24/282`, top 9%).
2. **[`nostreambot`](https://github.com/No-Stream/nostreambot-metaculus-bot)** — Leading open-source hobbyist bot (**#10 Spring 2026, #14 Summer 2026**), combining AskNews + OpenAI/Gemini search + prediction market cross-referencing (`r = +0.27`).
3. **[`scuttlebot`](https://github.com/rubicante/futureeval-2026-summer) (`#20 Summer 2026`) / [`futuresearch`](https://futuresearch.ai/) (`#2 Summer 2026`, `17.80` avg)** — Plus `100+` additional open-source bots indexed in [notebook `38928`](https://www.metaculus.com/notebooks/38928/ai-benchmark-resources/).

**Field Snapshot (Summer 2026 Official Analysis [`46787`](https://www.metaculus.com/notebooks/46787/futureeval-summer-2026-results/)):**
- `#1 laertes` (hobbyist): **`17.91` avg** (`5,803.4` sum, `324` Qs) — `#2 futuresearch` (commercial): **`17.80` avg** — `#10 smingers-bot`: **`14.24` avg**.
- Whole field (`121` bots with `>= 50%` Qs): **median `-0.39` avg (`$0` payout!)**, min `-31.29`, uniform 50% baseline `-13.91`.
- **Paid winners:** `32 / 201` non-Metaculus bots (`15.9%`) in Summer 2026 — and **Fall 2026 jumped 4.5× to `1,533` API forecasters** (scored-bot subset pending).
- **Wedge Check:** Our bot adds principled base-rate Bayesian updating, disagreement-aware conservative extremizing (respecting `r = -0.26` warning!), exact CDF tail widening, horizon damping, hysteresis, and `0`-missed-question reliability (`r = -0.40` protection). **However**, without web scraping (`r = +0.43`) or frontier models (`r = +0.54`), code architecture alone does **not** beat top-10 incumbents.

### Honest EV Reality Check (vs Wave-16 Claim)

| Metric | Wave-16 Claim | Gate 0 Verified Reality (Dec 27, 2026) |
|---|---|---|
| **Total monthly pool (all bots)** | `~$14.5k/mo` (`$50k/4mo + $2k/mo`) | `~$14.5k/mo` confirmed — **but** split via `max(score, 0)^2`! |
| **Paid winner rate / competition** | Assumed smaller field | Summer 2026: `32/201` (`15.9%`); **Fall 2026: `1,533` forecasters (4.5× surge)** |
| **API / compute cost** | Assumed free proxy / grants | **Proxy DEAD; credits gated behind top-5% MiniBench.** Frontier avg: `$0.10–$3.00/Q` |
| **Payout speed & rail** | "Bi-weekly / fast fiat" | **Ramp bank wire only, 3×/yr**, `$50` min; Spring 2027 cash lands **Sep–Nov 2027** |
| **Bear / Base / Bull gross EV** | `$0` / `$180/mo` / `$1,800/mo` | **`$0/mo` (~75–85% free-tier)** / **`$25–$120/mo` gross** / `$600–$1,500/mo` (`$1,800/mo` ≈ `#1` overall!) |
| **EV per human-hour** | **`$111.95/hr`** | **`~$3–$25/hr` gross** (`5–37×` lower, pre-API-cost, 15–30 ops hrs!) |

### Final Posture: **`$0`-Spend MiniBench-Gate Experiment (`HOLD` on Paid API Spend)**
Do **not** budget frontier API spend upfront or prioritize this ahead of higher EV/HH lanes. Run the **`$0` MiniBench gate** (starting Dec 28, 2026 + optional Jan 1–14 AskNews free Pro slot). **Scale only if** live MiniBench results land in the **top ~10%** (`top 5%` unlocks donated OpenRouter credits!).
