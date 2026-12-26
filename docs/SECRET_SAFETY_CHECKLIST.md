# Secret Safety & Pre-Push Audit Checklist

> Run **every check below** before creating or pushing to any GitHub repository (especially **public** repositories required for cash-prize code disclosure). Zero secrets, zero private phone numbers, zero personal emails, and zero upstream clone artifacts may ever enter git history.

---

## 1. Files That Must **Never** Be Committed

- [ ] `.env`, `.env.local`, `.env.*` (only `.env.example` with `REPLACE_ME` placeholders is allowed)
- [ ] `.upstream_template/` (read-only reference clone of `Metaculus/metac-bot-template` — must remain gitignored and excluded from commits)
- [ ] `state/`, `logs/`, `*.jsonl`, or cached API responses that might contain account metadata, tokens, or private bot comment drafts
- [ ] `__pycache__/`, `.pytest_cache/`, `.venv/`, `*.pyc`
- [ ] Private credentials (`*.pem`, `*.key`, `credentials.json`, `token.json`)
- [ ] Personal notes containing local paths with PII, phone numbers, WhatsApp numbers, or plaintext email addresses

Verify `.gitignore` explicitly covers `.env`, `.env.*` (with `!.env.example`), `.upstream_template/`, `state/`, `logs/`, `__pycache__/`, `.pytest_cache/`, and `*.pyc`.

---

## 2. Secret & PII Grep Check (Run Before `git init` / `git push`)

From inside `work/metaculus-futureeval-bot/` in PowerShell:

```powershell
# Scan for accidental tokens, keys, phone numbers, or personal emails
$patterns = @(
    'sk-[A-Za-z0-9]{16,}',
    'sk-or-v1-[A-Za-z0-9]{16,}',
    'sk-ant-[A-Za-z0-9_-]{16,}',
    'AIza[0-9A-Za-z_-]{20,}',
    'METACULUS_TOKEN\s*=\s*(?!REPLACE_ME|\$\{|<|\s*$)\S+',
    'Bearer\s+[A-Za-z0-9._-]{20,}',
    'Token\s+[A-Za-z0-9]{20,}',
    '@[A-Za-z0-9.-]*proton\.me',
    '@gmail\.com',
    '\+[0-9]{10,15}'
)
# Also append your own private phone digits / Telegram handle / OS username at scan time (never commit them into this script!)
Get-ChildItem -Recurse -File -Exclude '*.pyc' |
    Where-Object { $_.FullName -notmatch '\\\.upstream_template\\|\\\.git\\|\\__pycache__\\|\\\.pytest_cache\\' } |
    Select-String -Pattern ($patterns -join '|') |
    Select-Object Path, LineNumber, Line
```

- [ ] Command returns **0 matches** (or any intentional doc example is strictly fake placeholder text like `example@example.com` / `REPLACE_ME`).
- [x] Check `LICENSE` contains only `Copyright 2026 XYZyrAI` — **no** personal email, real name, or phone number.
- [x] Check `README.md` contains **no** personal email, Telegram handle, WhatsApp/phone number, or local OS username (`<USER_HOME>\...`).
- [x] Check `docs/SETUP_GUIDE_YOU.md` uses **generic placeholders** rather than plaintext personal contact details.
- [ ] Check `reports/backtest_dashboard.html` and `reports/*.json` contain zero live keys, tokens, or personal data before pushing.

---

## 3. GitHub Actions Security Hardening

Verify `.github/workflows/run_bot.yml` and `.github/workflows/ci.yml`:

- [x] **Least-privilege permissions:** Top-level `permissions: contents: read` in `run_bot.yml` (never default read/write token).
- [x] **No untrusted interpolation:** `inputs.tournament_id` is passed via `env: TOURNAMENT_ID` (never directly interpolated into shell); `inputs.dry_run` is typed `boolean`.
- [x] **Secrets via `env:` only:** Every secret (`METACULUS_TOKEN`, `OPENROUTER_API_KEY`, etc.) is passed via `${{ secrets.* }}` inside `env:` — **never** echoed, logged, serialized in artifacts, or printed in tracebacks.
- [x] **Safe default execution gate:** `OFFLINE_MODE=true` / `DRY_RUN=true` stays active unless repo variable **`ENABLE_LIVE_SUBMIT == 'true'`** is explicitly set by `[YOU]` and `dry_run != true`.
- [x] **No secret leaks in artifacts:** Uploaded workflow artifacts (logs/audit JSONL) redact `Authorization`, `Token`, `Bearer`, `api_key`, and known env secret values before writing to disk.
- [x] **Trusted Actions & timeouts:** Uses official `actions/checkout@v4`, `actions/setup-python@v5`, `actions/cache@v4`, and `actions/upload-artifact@v4` with `timeout-minutes: 15`.
- [x] **Concurrency protection:** `concurrency: { group: ${{ github.workflow }}, cancel-in-progress: false }` prevents overlapping cron runs from double-posting forecasts.

---

## 4. Runtime Safety Checks

- [x] `OFFLINE_MODE=true` hard-blocks outbound HTTP in unit tests & backtests (verified in `tests/test_adversarial_and_e2e.py`).
- [x] `DRY_RUN=true` logs exact payload structure without sending `POST` requests to Metaculus forecast/comment endpoints.
- [x] `SpendGuard` aborts cleanly before exceeding `MAX_SPEND_USD_PER_RUN`.
- [x] Log redactor masks token/key patterns (verified in `tests/test_adversarial_and_e2e.py`).
- [ ] Hard spend cap is **also** configured on the OpenRouter / LLM provider dashboard itself by `[YOU]` (defense in depth).

---

## 5. Pre-Push Verification Sign-Off

- [ ] `git status` shows **zero** unexpected files (no `.env`, no `.upstream_template/`, no temp scratch files).
- [ ] `git diff --cached` inspected line-by-line before first commit.
- [ ] Line endings clean (LF recommended for `.yml`, `.py`, `.sh`, `.md`).
- [x] Offline test suite passes (`33/33` passed in `0.327s` via `python -m unittest discover -s tests -v`; Node HTML check `NODE_HTML_OK scripts=1 questions=48`).
- [ ] Explicit `[YOU]` approval obtained before creating GitHub remote, pushing code, or flipping repo visibility to public.
