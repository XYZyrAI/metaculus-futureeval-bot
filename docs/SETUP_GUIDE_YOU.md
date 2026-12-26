# `[YOU]` Setup Guide (~15 Minutes, `$0` Default)

> **Before starting:** No external account, push, or paid API spend has been performed by agents. Verify the **honest EV reality check** in [OPTIONS_AND_ARCHITECTURE.md](OPTIONS_AND_ARCHITECTURE.md#global-rule-14--top-3-free--native-incumbents--ev-reality-check) first: with the Metaculus LLM Proxy discontinued and Fall 2026 entrants surging 4.5× to `1,533`, treat this as a **`$0`-spend MiniBench-gate R&D experiment**, not a `$111.95/hr` cash engine.
>
> **Privacy note:** Do **not** paste plaintext tokens, passwords, phone numbers, or personal emails into committed repo files. Reference your private local `ACCOUNTS_DIRECTORY.md` for which `XYZyrAI` email/vault entry to use (do **not** use personal `@SOLLIFE-ok` or `MAXZEUS VIP` accounts; keep `XYZyrAI` isolated).

---

## Upfront `[YOU]` Prerequisites

| Prerequisite | Owner | Approx. Time | Cost | Notes |
|---|---|---:|---:|---|
| Metaculus human account + linked **primary bot** account + `METACULUS_TOKEN` | `[YOU]` | `~3 min` | `$0` | Use your `XYZyrAI` builder email (recorded privately in local `ACCOUNTS_DIRECTORY.md`). Create at [`/accounts/settings/bots/`](https://www.metaculus.com/accounts/settings/bots/). First bot = primary (prize-eligible). |
| Mandatory FutureEval **Participation Form** | `[YOU]` | `~1 min` | `$0` | Required **every season** before submitting live forecasts (`4` required questions): [`forms.gle/aQdYMq9Pisrf1v7d8`](https://forms.gle/aQdYMq9Pisrf1v7d8). Also handles top-5% credit grant applications. |
| LLM API Key (`OPENROUTER_API_KEY` recommended) | `[YOU]` | `~3 min` | `$0` *(free models)* or capped `$5–$10` | **Metaculus LLM Proxy is discontinued.** Donated OpenRouter credits require **top 5% MiniBench or prior-season top 5%** (no guaranteed upfront credits). Start at `$0` free tier! |
| **AskNews Free Pro Application** *(Time-sensitive!)* | `[YOU]` | `~2 min` | `$0` | **Window: Jan 1–14, 2027** (`75` slots, FCFS, 4 mo Pro). Requires **LinkedIn profile with verified identity badge**. Email `metaculus@asknews.app` (details in Step 2). |
| Optional Free News Key (`KEENABLE_API_KEY` — future wiring) | `[YOU]` | `~1 min` | `$0` | Keyless Keenable works built-in (`1,000 req/hr` shared IP; no key needed in current `config.py`/`run_bot.yml`). Bot also includes `$0` `GDELT` + `Google News RSS` fallback. |
| GitHub repo `XYZyrAI/metaculus-futureeval-bot` + Actions Secrets/Variables | `[YOU]` | `~4 min` | `$0` | Start **private** while testing, then decide **public** (unlimited 20-min Actions minutes!) vs VPS — see Step 3. |
| Tax / Ramp Payout Onboarding *(only if winning `>= $50`)* | `[YOU]` | `~10 min` *(later)* | `$0` | **Ramp bank transfer only** (THB local FX or USD SWIFT for Thailand; `W-8BEN` non-U.S. / `W-9` U.S.). Paid **3×/year** (`Sep–Nov 2027` for Spring 2027). |

**Total upfront setup time:** `~15 min` · **Upfront cost:** `$0` (hard spend caps on both OpenRouter key dashboard and bot `MAX_SPEND_USD_PER_RUN`).

---

## Step 1 (~3 min) — Create Dedicated Metaculus Bot Account & Token

1. Create or log into your main human account at **https://www.metaculus.com/futureeval/participate/** using your dedicated `XYZyrAI` builder email (save credentials in Bitwarden/Proton Pass as `Bounties - Metaculus`).
   - *Ownership rule:* Whichever human (you in Thailand **or** your U.S.-citizen spouse) owns the main account completes KYC, surveys, live verification interview, and Ramp payout. **Collaborating couples/teams get ONE prize-eligible bot total** — do not create a second account.
2. Visit **https://www.metaculus.com/accounts/settings/bots/** (guide: [resources notebook 38928](https://www.metaculus.com/notebooks/38928/ai-benchmark-resources/#creating-your-bot-account-and-metaculus-token)).
3. Create **one** bot account (automatically designated **primary / prize-eligible**; any additional bots are auto-hidden secondary bots excluded from prizes & peer scoring).
4. Copy your **`METACULUS_TOKEN`** directly into your password manager (never commit it or paste it into code/chat).
5. Complete the mandatory **Spring 2027 Participation Form** (`4` required questions): **https://forms.gle/aQdYMq9Pisrf1v7d8**.
6. Record the Metaculus handle (not the token!) in your private local `ACCOUNTS_DIRECTORY.md`.

---

## Step 2 (~4 min) — Set Up LLM Access & Free Research Quota

1. **Primary LLM Key (OpenRouter — required since Metaculus LLM Proxy is discontinued):**
   - Go to **https://openrouter.ai/keys** and create a key named `metaculus-futureeval-bot`.
   - Set a **hard spending limit** directly inside OpenRouter (`$0` while validating free-tier models, or a capped `$5–$10` test budget only if you choose to advance past dry-runs).
   - **Donated OpenRouter Credits Note:** Metaculus issues OpenRouter credits (OpenAI, Anthropic, Google only; do **not** enable Exa `:online` plugins as they are uncovered) **only to non-commercial bots placing in the top 5% of a MiniBench this season or top 5% of the prior season**, while budget lasts. Check balance anytime via [OpenRouter API key endpoint](https://openrouter.ai/docs/api/api-reference/api-keys/get-current-api-key). Apply via **https://forms.gle/aQdYMq9Pisrf1v7d8** *after* earning top-5% qualification.
   - *(Optional alternatives)*: Existing free/promo credits on OpenAI (`OPENAI_API_KEY`), Anthropic (`ANTHROPIC_API_KEY`), or Google AI Studio (`GEMINI_API_KEY`).
2. **AskNews Free Pro (`75` slots, FCFS — Window: Jan 1–14, 2027!):**
   - Create a free account at **https://my.asknews.app** (API keys later at **https://my.asknews.app/en/settings/api-credentials**).
   - Between **January 1 and January 14, 2027**, email **`metaculus@asknews.app`** with all 3 required items:
     1. Your Metaculus bot name
     2. Your AskNews account email
     3. A **LinkedIn profile with a verified identity badge**
   - Grants **4 months of Pro access** (1 account per person/team).
3. **Zero-Cost Immediate Search Fallback (No Wait):**
   - **Keenable:** Keyless endpoint (`https://api.keenable.ai/v1/search/public`, `1,000 req/hr` shared IP) works out of the box in `retrieval.py` — no API key needed (`KEENABLE_API_KEY` is not yet wired into `config.py` / `run_bot.yml`; docs for future keyed `100k req/mo` upgrade: **https://docs.keenable.ai/rate-limits**).
   - **No-key fallback:** If AskNews/Exa/Tavily/Keenable are skipped or throttled, the bot automatically falls back to `$0` `GDELT` + `Google News RSS`.

---

## Step 3 (~4 min) — Create GitHub Repo & Configure Secrets / Variables

### Private vs Public Repository?
- **Prize Code-Disclosure Rule:** Solo founders and non-commercial hobbyists do **NOT** have to open-source private IP to claim cash prizes (only a description/overview + significant season updates + live verification interview/demo with Metaculus staff). Commercial teams (`>= 3` founders/employees/contractors) **must** open-source to remain prize-eligible.
- **GitHub Actions Minutes Caveat:** MiniBench questions open at random hours for only **3 hours**, making a **20-minute cron (`7,27,47 * * * *`, `~2,160 runs/mo`)** critical so you don't miss questions (survey: missing questions correlates **`r = -0.40`** with score!).
  - **Public repo:** **Unlimited** free GitHub Actions minutes at `$0/mo` (safe once [SECRET_SAFETY_CHECKLIST.md](SECRET_SAFETY_CHECKLIST.md) passes!).
  - **Private repo:** GitHub Free caps at **2,000 min/mo** (`2,160 runs/mo` risks pausing at month-end unless runs finish in `< 0.9 min`, cron is relaxed, or hosted on a VPS — see [OPTIONS_AND_ARCHITECTURE.md](OPTIONS_AND_ARCHITECTURE.md)).
- **Recommendation:** Start **private** for the first dry-run, run [SECRET_SAFETY_CHECKLIST.md](SECRET_SAFETY_CHECKLIST.md), then flip **public** (zero secrets!) so `7,27,47 * * * *` runs free and unlimited.

### Repo Creation & Settings
1. Create **`XYZyrAI/metaculus-futureeval-bot`** on GitHub (empty repo — no auto-generated README/gitignore).
2. *(Only after `[YOU]` review and approve the secret-audit output)* push this workspace folder (`work/metaculus-futureeval-bot/`) to `origin main`.
3. Open **Settings → Secrets and variables → Actions**:

**Repository Secrets** (`New repository secret` — matched verbatim to `.github/workflows/run_bot.yml`):
| Secret Name | Required? | Source |
|---|---|---|
| `METACULUS_TOKEN` | Yes (for live/API runs) | Step 1 (primary bot account token) |
| `OPENROUTER_API_KEY` | Yes (unless using direct provider keys) | Step 2 |
| `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` / `GEMINI_API_KEY` | Optional | Only if using direct provider keys |
| `LLM_PROXY_API_KEY` | Optional | Only if custom OpenAI-compatible proxy (`LLM_PROXY_BASE_URL` var) is set |
| `ASKNEWS_API_KEY` *(or `ASKNEWS_CLIENT_ID` + `ASKNEWS_SECRET`)* | Optional | Only if AskNews Pro slot granted |
| `EXA_API_KEY` / `TAVILY_API_KEY` | Optional | Optional paid search upgrades |

**Repository Variables** (`Variables` tab → `New repository variable` — matched verbatim to `.github/workflows/run_bot.yml`):
| Variable Name | Default in Workflow | Recommended Start | Purpose |
|---|---|---|---|
| `TOURNAMENT_ID` | `bot-testing-area` | `bot-testing-area` *(then `minibench` / `33232`)* | `32977`/`bot-testing-area` (smoke test), `33234`/`minibench` (opens **Dec 28, 2026**), `33232`/`spring-futureeval-2027` (opens **Jan 25, 2027**) |
| `ENABLE_LIVE_SUBMIT` | **`false`** | **`false`** | Master safety gate — stays `OFFLINE_MODE=true` + `DRY_RUN=true` until explicitly flipped to `true` |
| `MAX_SPEND_USD_PER_RUN` | `0.50` | `0.25` *(or `0.50`)* | Hard per-run LLM cost ceiling enforced by `SpendGuard` |
| `MAX_QUESTIONS_PER_RUN` | `25` | `25` | Mitigates missed-question penalty (`r = -0.40` in Summer 2026 survey!) |
| `ENABLE_POST_COMMENT` / `COMMENT_IS_PRIVATE` | `true` / `true` | `true` / `true` | Mandatory private reasoning comment for prize eligibility |
| `SKIP_ALREADY_FORECASTED` | `true` | `true` | Server-side dedup (`my_forecasts.latest.forecast_values`) |
| `REFORECAST_HOURS` | `168` | `168` | Minimum hours before reconsidering an already-forecasted question |
| `ENSEMBLE_MODELS` | `""` | *(optional)* | Comma-separated `provider:model` specs (e.g., `openrouter:anthropic/claude-sonnet-4,openrouter:openai/gpt-4.1`) |

---

## Step 4 (~2 min) — Run 1 Manual Dry-Run (`dry_run=true`)

1. Open **Actions** tab → click **I understand my workflows, go ahead and enable them**.
2. Select the bot workflow (`.github/workflows/run_bot.yml`) → click **Run workflow**.
3. Keep `dry_run` = **`true`** (default) and click green **Run workflow**.
4. Inspect completed run logs & artifacts:
   - Exit code `0`, zero uncaught exceptions.
   - Zero API keys, tokens, or `Authorization` headers printed.
   - Valid payload previews: binary `[0.001, 0.999]` (template default `[0.01, 0.99]`), monotone numeric CDF (`201` pts / `inbound_outcome_count + 1` discrete), MC simplex summing to `1.0`.
   - Spend summary is `$0.00` (offline) or safely below `MAX_SPEND_USD_PER_RUN`.
5. *(Optional live API smoke test — zero leaderboard impact)*: Test against `TOURNAMENT_ID=bot-testing-area` (`https://www.metaculus.com/tournament/bot-testing-area/`), then switch to your bot account (**Settings → My Forecasting Bots → Switch to bot account**) to confirm both forecast **and** private reasoning comment (`is_private: true`) posted cleanly.

---

## Step 5 (~2 min) — Go Live & Prize-Claim Checklist

1. **Recommended gated launch sequence:**
   - **Dec 28, 2026+ (MiniBench `33234` / `"minibench"`, `$1,000`/round, bi-weekly Mondays):** Flip `TOURNAMENT_ID=minibench` and **`ENABLE_LIVE_SUBMIT=true`** using **`$0` free-tier models** first (plus AskNews if won in Jan 1–14 window).
   - **Gate check before spending any money:** Only consider funding frontier API credits (`$10–$30+`) **if** the bot clears **top ~10%** on MiniBench (or hits **top 5%** to unlock Metaculus's donated OpenRouter credits!).
   - **Jan 25, 2027 (Spring 2027 FutureEval `33232` / `"spring-futureeval-2027"`, `$50,000`):** Switch `TOURNAMENT_ID=33232` (closes **2027-07-15**; cash settles **Sep–Nov 2027**).
2. **Never edit, tweak, or rerun live tournament forecasts manually** once questions open (strict compliance rule — see [COMPLIANCE_AND_RULES.md](COMPLIANCE_AND_RULES.md)).
3. **Log every round** in root workspace `data/ev_calibration_log.json` and run `calc_ev.py --calibrate` after resolution.
4. **Pause anytime:** `Actions → <workflow> → ... → Disable workflow`, or flip `ENABLE_LIVE_SUBMIT=false`.

### Prize-Claim & Ramp Payout Checklist (If Earning `>= $50`)
- [ ] Run [SECRET_SAFETY_CHECKLIST.md](SECRET_SAFETY_CHECKLIST.md) before sharing any code or architecture docs with staff.
- [ ] Keep bot architecture overview + changelog of significant seasonal updates + Actions logs proving autonomous operation.
- [ ] Be ready for a live verification interview/demo with Metaculus staff (keep contact email monitored; no AI spam!).
- [ ] Complete **Ramp Bill Pay** onboarding (`$50` minimum payout; smaller prizes forfeited/redistributed; **no crypto/Tremendous**):
  - **Thailand account owner:** Local **THB** FX transfer or **USD** SWIFT wire + IRS **Form W-8BEN** (confirm final tax/treaty handling with a tax advisor).
  - **U.S.-citizen spouse account owner** *(only if registered as the sole/primary owner)*: U.S. bank ACH/wire + IRS **Form W-9**.
