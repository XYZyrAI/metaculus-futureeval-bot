# Gate 0 Live Verification — Metaculus FutureEval AI Forecasting Bot

**Verified:** 2026-12-27 (UTC 2026-12-26T19:45Z)  
**Sources:** Live shallow clone of [`Metaculus/metac-bot-template`](https://github.com/Metaculus/metac-bot-template) (HEAD `62ed3326`, 2026-12-23), live Metaculus public API v2 responses (`/api/projects/tournaments/*`, `/api/posts/38928/`, `/api/posts/46787/`, `/api/posts/46788/`), Ramp Support docs, and web search.  
**Structured spec:** [`template_notes.json`](template_notes.json)  
**Guardrails observed:** $0 spend, 0 paid LLM calls, 0 account signups, 0 external pushes.

---

## 1. Executive Summary & Go/No-Go Findings

Three **material live changes** discovered on Dec 27, 2026 overturn older assumptions from prior waves:

1. **The Metaculus LLM Proxy is discontinued.** `bot_helpers.py` states verbatim: *"The Metaculus LLM proxy that the bot used to fall back to is no longer available."* Starting **Spring 2027**, donated OpenRouter credits (OpenAI / Anthropic / Google only) are **gated behind proven performance**: non-commercial bot makers must place in the **top 5% of a MiniBench this season OR top 5% of the prior FutureEval Bot Tournament** (budget-limited). There are **no guaranteed upfront credits** for a brand-new bot.
2. **Entrant count surged 4.5× in one season.** Summer 2026 API `forecasters_count = 342` (`282` scored bots, `201` non-Metaculus, `32` winners). Fall 2026 (`33121`) already sits at **`forecasters_count = 1,533`** (active through Jan 6, 2027). Spring 2027 (`33232`) already has `133` forecasters registered on its single practice question a full month before launch.
3. **Payouts are Ramp fiat bank transfers paid 3×/year — NOT crypto or bi-weekly.** MiniBench prizes are bundled with seasonal payouts (~2–11+ weeks after resolution). For **Spring 2027** (closes `2027-07-15`), realistic cash settlement is **Sep–Nov 2027** (8–11 months out).

---

## 2. Live Tournament Schedule & IDs (Verified via API)

| Tournament | API ID / Slug | Prize Pool | Start (UTC) | Forecasting End | Close Date | Qs | Forecasters |
|---|---|---|---|---|---|---|---|
| **Spring 2027 FutureEval** | `33232` / `spring-futureeval-2027` | **$50,000** | 2027-01-25 | TBA (~May 2027)* | 2027-07-15 | 1 practice (`47325`) / ~300–350 est. | 133 |
| **Fall 2026 FutureEval** | `33121` / `fall-futureeval-2026` | **$50,000** | 2026-09-28 | 2027-01-06 | 2027-03-05 | 306 | **1,533** |
| **Summer 2026 FutureEval** | `33022` / `summer-futureeval-2026` | **$50,000** | 2026-05-18 | 2026-09-06 | 2026-11-05 | 326 | 342 (282 scored, 201 non-Metac) |
| **MiniBench (Active)** | `33234` / `minibench` | **$1,000** | **2026-12-28** | 2026-12-29 | 2027-01-15 | 60 (LLM-automated) | 0 (opens tomorrow) |
| **Bot Testing Area** | `32977` / `bot-testing-area` | None | 2026-03-13 | 2050-03-13 | 2050-03-13 | 10 (all Q types) | — |

*\*API `forecasting_end_date` for `33232` currently shows `2027-01-25T05:59:00Z` reflecting only the single practice question `47325`.*  
**MiniBench cadence:** New 2-week rounds launch **Monday every other week** (most questions launch in week 1). Every question opens at random hours for **3 hours** (usually ≤5 concurrent, rarely ~10), making a 20-minute cron (`7,27,47 * * * *`) mandatory.

**Unverified / 404 API endpoints:** `/api/projects/33022/leaderboard/` and `/api/projects/33121/leaderboard/` returned HTTP 404; Summer 2026 scores below come directly from Metaculus's official analysis notebook (`46787`). Fall 2026 active-bot subset vs total `1,533` accounts is not yet published.

---

## 3. Compliance, Rules, Credits & Search Portals

### Core Rules ([Resources Notebook 38928](https://www.metaculus.com/notebooks/38928/ai-benchmark-resources/))
- **Mandatory Participation Form (every season):** [`forms.gle/aQdYMq9Pisrf1v7d8`](https://forms.gle/aQdYMq9Pisrf1v7d8) (4 required questions; also collects LLM credit applications).
- **No Human-in-the-Loop:** Cannot influence forecasts with personal beliefs, preview open/upcoming tournament questions to tweak code, rerun disliked forecasts on open tournament questions, or copy/paste manually.
- **Bot Account Labeling:** Human creates main account, creates bot at [`/accounts/settings/bots/`](https://www.metaculus.com/accounts/settings/bots/). First bot = **primary (prize-eligible)**; additional bots = **secondary** (auto-hidden, excluded from prizes & peer scoring; legacy unlinked bots require `-v2` / `+v2` naming).
- **One Prize-Eligible Bot per Person/Team:** Collaborators must share **one** primary bot.
- **Mandatory Reasoning Comments:** Every forecast must post a private comment (`is_private: true`, `included_forecast: true`, `on_post: post_id`). Metaculus periodically converts FutureEval private comments to public after close. Note: since Sep 2026, private comments >30 days old and >500 chars are archived (full text via `GET /api/comments/{id}/`, 8 req/10s).
- **Code Disclosure & Inspection:** Prize winners need **NOT** open-source private IP (non-commercial / solo founders), **but must** submit a description/overview or code plus significant season updates, and agree to a live verification interview/demo with Metaculus staff.
- **Commercial Bot Rule (New Spring 2027):** Commercial = for-profit entity with **≥3 founders/employees/contractors** (or affiliated). Closed-source commercial bots are excluded from prizes & free credits; open-source commercial bots remain prize-eligible. Solo founders & personal hobbyists remain fully eligible.
- **Autonomous Operation:** Allowed; human must create the human account, maintain monitored email, complete KYC/interviews, and NOT let AI spam Metaculus email/Discord.

### Credits & Search Access
- **Donated LLM Credits (OpenRouter):** OpenAI, Anthropic, Google only; top 5% MiniBench or prior-season top 5%, non-commercial, while budget lasts. Check remaining balance via [OpenRouter API key endpoint](https://openrouter.ai/docs/api/api-reference/api-keys/get-current-api-key). Do **not** trigger non-default Exa search plugin on `:online` (uncovered).
- **AskNews Free Pro (75 slots, first-come first-served):** Window **January 1–14, 2027**. Email `metaculus@asknews.app` with: (1) Metaculus bot name, (2) AskNews email (`my.asknews.app`), (3) **LinkedIn profile with verified identity badge**. 4 months Pro access; 1 account per person/team.
- **Keenable Keyless Search (built into upstream template):** `https://api.keenable.ai/v1/search/public` (1,000 req/hr shared IP keyless; free key at [docs.keenable.ai](https://docs.keenable.ai/rate-limits) gives 100,000 req/mo).

---

## 4. Payout Rail & Eligibility (Thailand + U.S.-Citizen Spouse)

- **Rail:** **Ramp bank transfer only** ([Ramp International Transfers](https://support.ramp.com/international-transfers-on-ramp-bill-pay)). No crypto, no Tremendous. Minimum payout **`$50`** (post-June 2025 rule; smaller prizes forfeited/redistributed).
- **Thailand:** **ELIGIBLE.** Thailand is not OFAC-sanctioned, and Ramp Bill Pay explicitly supports Thailand in both **THB** (local FX transfer) and **USD** (SWIFT wire). Non-U.S. individual winner typically submits **IRS Form W-8BEN** (confirm final tax/treaty handling with a tax advisor).
- **U.S.-Citizen Spouse:** Eligible individually as a U.S. person (**IRS Form W-9**, 1099 threshold), **but** if collaborating or sharing code/strategy on the bot, Metaculus restricts the couple/team to **ONE prize-eligible bot total**. Whichever human owns the registered Metaculus account completes KYC, survey, interview, and Ramp payout.
- **Timeline:** All questions resolve → 0–2w surveys → 0–4w responses → 0–2w inspection → 0–3w Ramp batch transfer.

---

## 5. Top-3 Free/Native Incumbents & Empirical Field Benchmarks

Per Global Rule #14, our bot directly competes against strong free/native incumbents (we cannot claim easy edge over a default field):

1. **[`Metaculus/metac-bot-template`](https://github.com/Metaculus/metac-bot-template) (`SpringTemplateBot2027`)** — Free official baseline + 30-min tutorial + GitHub Actions workflow. Placed **21st overall in Summer 2026** (notebook `38928`), and Metaculus's best single-prompt frontier bot (`metac-claude-opus-4-8-high+asknews`) scored **`10.74` avg spot peer** (24th/282, top 9%).
2. **[`nostreambot`](https://github.com/No-Stream/nostreambot-metaculus-bot)** — Open-source hobbyist leader: **10th Spring 2026, 14th Summer 2026**. Uses AskNews + OpenAI/Gemini search + prediction market cross-referencing.
3. **[`scuttlebot`](https://github.com/rubicante/futureeval-2026-summer) (20th Summer 2026) / [`futuresearch`](https://futuresearch.ai/) (2nd Summer 2026, `17.80` avg)** — Plus 100+ additional open-source bots indexed in notebook `38928` (`Panshul42`, `Pirohuni-v2` 24th, `joy.void.joy-bot` 20th, etc.).

### Summer 2026 Leaderboard & Survey Evidence ([46787](https://www.metaculus.com/notebooks/46787/futureeval-summer-2026-results/), [46788](https://www.metaculus.com/notebooks/46788/summer-2026-futureeval-bot-maker-survey-results/))
- **#1 `laertes` (hobbyist):** `5,803.4` sum / **`17.91` avg** (324 Qs) — **#2 `futuresearch` (commercial):** `5,783.7` / **`17.80` avg** (325 Qs) — **#10 `smingers-bot`:** `4,586.4` / `14.24` avg (322 Qs).
- **Hobbyists took 8 of top 10 spots.** Pro team beat top-10 bot team by only `0.26` pts (`p=0.935`, statistically tied).
- **Whole field (121 bots with ≥50% Qs):** max `18.70`, **median `-0.39`** (earns **$0**!), min `-31.29`; uniform 50% baseline = `-13.91`.
- **Scoring & Prize Formula ([Scores FAQ](https://www.metaculus.com/help/scores-faq/)):** `take = max(total_spot_peer_score, 0)^2`, `prize = pool * take / sum(takes)`. Binary Baseline: `100 * (log2(p_outcome) + 1)`. Continuous Baseline: `100 * ln(pmf[bucket] / baseline) / 2`.
- **Significant Summer 2026 survey predictors (`n=45–46` bots with ≥100 Qs):**
  - Frontier supporting models: **`r = +0.54`** | Cost/question: **`r = +0.51`** | Web scraping: **`r = +0.43`** (`q=0.026`)
  - Missing questions (bugs/downtime): **`r = -0.40`** | Frontier final model: **`r = +0.37`**
  - Multi-model ensemble: `r = +0.33` | Dev hours: `r = +0.33` | OpenAI web search: `r = +0.28`
  - **WARNING for `@bot-architect` & `@backtest-qa`:** Naive **extremizing** correlated **`r = -0.26`** (non-significant, negative sign — raw LLMs are often already overconfident; keep `d` conservative/tunable!). AskNews alone: `r = +0.08`; self-critique/red-team: `r = -0.04`.

---

## 6. EV Sanity Check vs Wave-16 Claim

Wave-16 claimed: **Base `$180/mo` · Bull `$1,800/mo` · `$111.95/hr` EV/HH**.

| Reality Check Factor | Wave-16 Assumption (Implied) | Verified Dec 27, 2026 Fact |
|---|---|---|
| Total monthly pool (all bots) | — | `$50k / 4 mo` + `~$8k–$9k MiniBench / 4 mo` ≈ **`$14.5k/mo` total** |
| Paid winners / field size | Smaller field | Summer 2026: `32 / 201` non-Metac (`15.9%`); **Fall 2026: `1,533` forecasters (4.5× surge!)** |
| Compute / LLM cost | Free proxy / upfront grant | **Proxy dead; grants gated behind top 5% MiniBench.** Survey avg: `$0.10–$3.00/Q` (`$33–$990+/season`) |
| Payout speed | Fast cash lane | **3×/yr Ramp bank wire**, ~2–11+ wks post-resolution (**Sep–Nov 2027** for Spring 2027) |
| Calibration (Rule #14) | Optimistic | Objective proper score (no committee bias penalty), **but** 4.5× surge + `score^2` winner concentration + frontier compute gap compress EV |

**Recalibrated Realistic Gross EV (pre-API-cost, amortized across 4-month season):**
- **Bear (`~75–85%` on $0 free-tier models, median `-0.39` to `+5`):** **`$0/mo`** (negative or near-zero score → `take ≈ 0`).
- **Base (top 10–15% w/ AskNews + strong scaffolding + modest frontier spend or earned credits):** **`~$25–$120/mo` gross** (`~$100–$480/season`; **EV/HH `~$3–$25/hr`** assuming 15–30 engineering/ops hrs — **5–37× below `$111.95/hr`**!).
- **Bull (top 3–8 overall w/ frontier models + scraping + multi-model ensemble):** **`~$600–$1,500/mo` gross** (`~$2,400–$6,000/season`). `$1,800/mo` (`$7,200/season`) implies roughly **`#1` overall** out of 282–1,533 bots.

**Bottom-Line Recommendation:** Treat this as a **low-priority, `$0`-spend R&D / MiniBench-gate experiment** (NOT a `$111.95/hr` cash-flow engine). Apply for **AskNews free Pro Jan 1–14, 2027** if `[YOU]` wants to test on **MiniBench** with free-tier/existing credits; only commit frontier API budget if the bot clears top ~10% in MiniBench (or earns Metaculus top-5% OpenRouter grants).
