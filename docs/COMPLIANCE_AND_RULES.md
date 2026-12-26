# Compliance, Tournament Rules & Eligibility Matrix

> **Verified:** Dec 27, 2026 against live [`Metaculus/metac-bot-template`](https://github.com/Metaculus/metac-bot-template) (`62ed3326`), Metaculus official notebooks ([Resources `38928`](https://www.metaculus.com/notebooks/38928/ai-benchmark-resources/), [Summer 2026 Results `46787`](https://www.metaculus.com/notebooks/46787/futureeval-summer-2026-results/), [Survey `46788`](https://www.metaculus.com/notebooks/46788/summer-2026-futureeval-bot-maker-survey-results/)), and [Ramp International Transfers](https://support.ramp.com/international-transfers-on-ramp-bill-pay). See [`GATE0_VERIFICATION.md`](GATE0_VERIFICATION.md) and [`template_notes.json`](template_notes.json) for raw verified fields.
>
> **Disclaimer:** Operational compliance checklist only — **not legal or tax advice**. Confirm final tax reporting (`W-8BEN` / `W-9` / treaty rules) with a qualified tax advisor before claiming prizes.

---

## 1. Core Rules & Compliance Matrix

| Rule Area | Verified Live Requirement | Bot Design Control | Status |
|---|---|---|---|
| **Dedicated Bot Account & Labeling** | Human creates main account and adds bot at [`/accounts/settings/bots/`](https://www.metaculus.com/accounts/settings/bots/). First bot = **primary (prize-eligible)**; additional bots = **secondary** (auto-hidden, excluded from prizes & peer scoring; legacy unlinked bots require `-v2` / `+v2`). | Authenticates solely via dedicated primary bot's `METACULUS_TOKEN`; clean `BOT_USER_AGENT`. Never mixes human credentials. | **PASS** *(after `[YOU]` Step 1)* |
| **One Prize-Eligible Bot per Person / Team** | Collaborators, teams, or collaborating couples may operate **ONE** prize-eligible primary bot total. | Single `XYZyrAI` primary bot account only. Do **not** register separate bots for spouse/team on shared code/strategy. | **PASS** *(enforced operationally)* |
| **Strictly Autonomous Operation** | Cannot influence forecasts with personal beliefs, preview open/upcoming tournament questions to tweak code, rerun disliked forecasts on open tournament questions, or copy/paste manually. | Automated GitHub Actions cron submits end-to-end with zero manual forecast edits. Offline tuning uses synthetic/historical backtests or `bot-testing-area` only. | **PASS** *(requires `[YOU]` discipline)* |
| **Mandatory Participation Form** | Required **every season** before submitting live forecasts (`4` required questions at [`forms.gle/aQdYMq9Pisrf1v7d8`](https://forms.gle/aQdYMq9Pisrf1v7d8)). | Gate Step 1 in `SETUP_GUIDE_YOU.md` **before** enabling `ENABLE_LIVE_SUBMIT=true`. | **FLAG — `[YOU]` action required** |
| **Mandatory Private Reasoning Comments** | Every forecast **must** post a private comment (`POST /api/comments/create/`, `is_private: true`, `included_forecast: true`, `on_post: post_id`). Metaculus periodically makes comments public after close. Note: since Sep 2026, private comments `> 30` days old & `> 500` chars are archived (full text via `GET /api/comments/{id}/`, `8 req/10s`). | Bot posts structured reasoning comment with `is_private: true` and `included_forecast: true` on every live forecast. | **PASS** *(verify `ENABLE_POST_COMMENT=true` on live)* |
| **Code Disclosure & Inspection** | Solo founders / non-commercial hobbyists do **NOT** have to open-source private IP, **but must** submit a description/overview (or code) plus significant season updates, and agree to a **live verification interview/demo** with Metaculus staff. | Repo includes MIT `LICENSE`, clean modular code, secret-free docs, reproducible tests, and redacted JSONL audit logs proving autonomous runs. | **PASS** |
| **Commercial Bot Rule (New Spring 2027)** | Commercial = for-profit entity with **`>= 3` founders/employees/contractors** (or affiliated). Closed-source commercial bots are **excluded** from prizes & credits; open-source commercial bots remain eligible. Solo founders & personal hobbyists remain fully eligible. | Solo builder (`XYZyrAI`, `< 3` people) and MIT-licensed codebase if published publicly — doubly compliant. | **PASS** |
| **LLM Proxy & Credit Grants** | **Metaculus LLM Proxy is discontinued** (confirmed verbatim in `bot_helpers.py`). Donated OpenRouter credits (OpenAI, Anthropic, Google only; **no** Exa `:online` plugin) require **top 5% MiniBench this season OR top 5% prior FutureEval**, non-commercial, while budget lasts. | Uses DIY `OPENROUTER_API_KEY` (with hard key limit + `SpendGuard`). Does not depend on dead proxy or misrepresent track record/commercial status. | **PASS** |
| **AskNews Free Pro Rules** | `75` slots FCFS (**Jan 1–14, 2027**), 4 months Pro, **1 account per person/team**. Requires LinkedIn verified identity badge. | Single application only via `[YOU]` Step 2; zero multi-account farming. | **FLAG — optional Jan 1–14 window** |
| **Human Oversight & Anti-Spam** | Human must create the main account, maintain a monitored email, complete KYC/interviews, and **not** let AI spam Metaculus email or Discord. | Bot interacts strictly with documented forecast/comment APIs (`20-min` staggered cron, `SKIP_ALREADY_FORECASTED=true`, `429/5xx` backoff, `MAX_QUESTIONS_PER_RUN`). Zero automated email/Discord messaging. | **PASS** |
| **API Bounds & Mathematical Validity** | Binary API hard bounds `[0.001, 0.999]` (template `[0.01, 0.99]`); MC dict summing to `1.0`; numeric CDF `201` pts (discrete `inbound_outcome_count + 1`), open-bound tail mass `>= 0.001`, min step `>= 5e-5`, max PMF `0.2 * (200/(cdf_size-1))` (`0.19` w/ wiggle room at `201` pts). | Enforced deterministically in `distributions.py` and verified by unit/adversarial tests. | **PASS** *(confirm with `@backtest-qa`)* |
| **Secret & PII Hygiene** | Never expose API keys, tokens, personal emails, or phone numbers when sharing code/repos for inspection or public GitHub. | Enforced by `.gitignore`, secret redactor, and `docs/SECRET_SAFETY_CHECKLIST.md`. | **PASS** |

---

## 2. Payout Rail & Jurisdiction Eligibility (Thailand + U.S.-Citizen Spouse)

| Factor | Verified Dec 27, 2026 Fact | Impact / Action |
|---|---|---|
| **Payment Provider / Rail** | **Ramp Bill Pay bank transfer only** ([docs](https://support.ramp.com/international-transfers-on-ramp-bill-pay)). **No crypto**, **no Tremendous**, no gift cards. | Plan strictly for fiat bank receipt (`$0` crypto payout expectation). |
| **Minimum Payout** | **`$50 USD`** (post-June 2025 rule; smaller prizes are forfeited/redistributed). | Very low MiniBench placements `< $50` won't pay out independently (MiniBench prizes bundle with seasonal payouts 3×/yr!). |
| **Payout Cadence & Lag** | **3× per year** (MiniBench bundled with seasonal tournaments). Lag post-resolution: `2–11+` weeks (surveys `0–2w`, responses `0–4w`, inspections `0–2w`, Ramp batch `0–3w`). | **Spring 2027** closes `2027-07-15` → cash arrives roughly **Sep–Nov 2027** (`8–11 months` out). |
| **Thailand Eligibility** | **ELIGIBLE.** Thailand is not OFAC-sanctioned; Ramp Bill Pay explicitly supports Thailand in **THB** (local FX transfer) and **USD** (SWIFT wire). | Typically requires **IRS Form W-8BEN** + Ramp KYC onboarding for non-U.S. individual winner. |
| **U.S.-Citizen Spouse Eligibility** | **ELIGIBLE individually** (U.S. bank + **IRS Form W-9**, 1099 reporting), **BUT** collaborating couples/teams get **ONE prize-eligible bot maximum**. | Pick **one** legal owner before launch — whichever human owns the registered account completes KYC, interview, tax form, and receives payment. Do not split identities or run two bots. |

---

## 3. Prohibited Actions (Zero Tolerance)

1. **Human edits or reruns on live tournament questions:** Never rerun a bot prediction because you dislike the output, and never hand-edit via the web UI once a question opens.
2. **Duplicate / sock-puppet bot accounts:** Never create a second account (including under a spouse) sharing strategy/code to increase prize variance odds.
3. **Public leaks of live forecasts mid-round:** Keep reasoning comments `is_private: true` (Metaculus handles post-close conversion to public).
4. **Skipping reasoning comments:** Missing mandatory private comments disqualifies forecasts from prize eligibility.
5. **Unbounded spend or violating AskNews/OpenRouter/Keenable limits:** Keep `SpendGuard` + provider dashboard caps active at all times.
6. **AI spam:** Never automate emails to Metaculus staff or posts into Metaculus Discord.
