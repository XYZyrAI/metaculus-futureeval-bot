"""Adversarial breaker tests, security checks, and end-to-end offline CLI smoke tests."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import unittest
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from futureeval_bot.bot import FutureEvalBot, default_offline_questions  # noqa: E402
from futureeval_bot.config import (  # noqa: E402
    BotConfig,
    OfflineModeError,
    SpendCapExceededError,
    redact_secrets,
)
from futureeval_bot.distributions import (  # noqa: E402
    validate_cdf,
    validate_multiple_choice,
)
from futureeval_bot.ensemble import EnsembleForecaster  # noqa: E402
from futureeval_bot.llm_providers import (  # noqa: E402
    LLMResponse,
    OpenAICompatibleProvider,
    SpendGuard,
    estimate_cost_usd,
    execute_with_retry,
    parse_binary_response,
    parse_multiple_choice_response,
    parse_numeric_response,
)
from futureeval_bot.models import NewsArticle, Question  # noqa: E402
from futureeval_bot.retrieval import (  # noqa: E402
    MockNewsProvider,
    RetrievalChain,
    filter_and_dedup_articles,
)
from futureeval_bot.state import AuditLogger, StateStore  # noqa: E402


class _RaisingSpendLLM:
    def __init__(self, guard: SpendGuard) -> None:
        self.model_name = "mock-costly"
        self._guard = guard

    def complete(self, prompt: str, *, max_tokens: int = 1200, temperature: float = 0.3) -> LLMResponse:
        self._guard.check_reserve(0.60, label="simulated_expensive_call")
        return LLMResponse(text='{"probability": 0.55}', model=self.model_name, cost_usd=0.60)


class _GarbageLLM:
    model_name = "mock-garbage"

    def complete(self, prompt: str, *, max_tokens: int = 1200, temperature: float = 0.3) -> LLMResponse:
        return LLMResponse(text="Sorry I truncated mid sentence ```json {broken", model=self.model_name)


class TestAdversarialBreakers(unittest.TestCase):
    def test_malformed_and_truncated_llm_json(self) -> None:
        with self.assertRaises(ValueError):
            parse_binary_response('```json\n{"probability": "not-a-num"\n')
        with self.assertRaises(ValueError):
            parse_binary_response('{"probability": "NaN"}')
        with self.assertRaises(ValueError):
            parse_numeric_response('{"percentiles": {"50": "inf"}}')
        with self.assertRaises(ValueError):
            parse_numeric_response("no numbers here at all")
        with self.assertRaises(ValueError):
            parse_multiple_choice_response('{"option_probabilities": {"A": 0.5}}', ["A", "B"])

        # Valid fallback regex still works cleanly when JSON wrapper is truncated
        p, _, _, _, warnings = parse_binary_response("Thinking... truncated\nProbability: 63%")
        self.assertAlmostEqual(p, 0.63, places=6)
        self.assertIn("used_regex_fallback", warnings)

        pcts, _, _, pwarn = parse_numeric_response("P10: 12.5\nP50: 25\nP90: 41.2")
        self.assertEqual(pcts, {10.0: 12.5, 50.0: 25.0, 90.0: 41.2})
        self.assertIn("used_regex_percentile_fallback", pwarn)

    def test_empty_news_results_still_forecasts_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = BotConfig(
                offline_mode=True,
                dry_run=True,
                state_file=str(Path(tmp) / "state.json"),
                audit_log_file=str(Path(tmp) / "audit.jsonl"),
            )
            empty_retrieval = RetrievalChain([MockNewsProvider({})])
            q = default_offline_questions()[0]
            bot = FutureEvalBot(cfg, retrieval=empty_retrieval)
            summary = bot.run(questions=[q])
            self.assertEqual(summary.forecasted_count, 1)
            self.assertEqual(summary.failed_count, 0)
            self.assertEqual(summary.submitted_count, 0)

    def test_temporal_cutoff_blocks_post_cutoff_articles(self) -> None:
        cutoff = "2026-06-01T12:00:00Z"
        articles = [
            NewsArticle(title="Valid pre-cutoff", url="https://example.org/pre", summary="ok", source="s", published_at="2026-05-31T23:59:00Z"),
            NewsArticle(title="Exact cutoff", url="https://example.org/eq", summary="ok", source="s", published_at="2026-06-01T12:00:00Z"),
            NewsArticle(title="LEAK post-cutoff", url="https://example.org/leak", summary="bad", source="s", published_at="2026-06-01T12:00:01Z"),
        ]
        kept = filter_and_dedup_articles(articles, max_articles=10, cutoff_time=cutoff)
        titles = {a.title for a in kept}
        self.assertIn("Valid pre-cutoff", titles)
        self.assertIn("Exact cutoff", titles)
        self.assertNotIn("LEAK post-cutoff", titles)
        # Test undated articles blocked when cutoff_time is set (allow_undated=False default)
        articles_with_undated = articles + [
            NewsArticle(title="Undated live article", url="https://example.org/undated", summary="no ts", source="s", published_at=None),
        ]
        kept_strict = filter_and_dedup_articles(articles_with_undated, max_articles=10, cutoff_time=cutoff)
        self.assertNotIn("Undated live article", {a.title for a in kept_strict})
        kept_lenient = filter_and_dedup_articles(articles_with_undated, max_articles=10, cutoff_time=cutoff, allow_undated=True)
        self.assertIn("Undated live article", {a.title for a in kept_lenient})

    def test_http_429_and_5xx_retry_exponential_backoff(self) -> None:
        calls = {"n": 0}
        sleeps: list[float] = []

        def flaky() -> tuple[int, str]:
            calls["n"] += 1
            if calls["n"] == 1:
                return 429, "rate limited"
            if calls["n"] == 2:
                return 503, "unavailable"
            return 200, '{"ok": true}'

        status, body = execute_with_retry(flaky, max_retries=3, base_delay_seconds=1.0, sleep_fn=sleeps.append)
        self.assertEqual(status, 200)
        self.assertEqual(calls["n"], 3)
        self.assertEqual(len(sleeps), 2)
        self.assertGreater(sleeps[1], sleeps[0] * 1.1)  # exponential growth

        # Non-retryable 400 stops immediately
        bad_calls = {"n": 0}
        def client_err() -> tuple[int, str]:
            bad_calls["n"] += 1
            return 400, "bad request"
        status_bad, _ = execute_with_retry(client_err, max_retries=3, base_delay_seconds=0.5, sleep_fn=lambda _: None)
        self.assertEqual(status_bad, 400)
        self.assertEqual(bad_calls["n"], 1)

    def test_duplicate_cron_dedup_local_and_metaculus(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "state.json"
            audit_path = Path(tmp) / "audit.jsonl"
            cfg = BotConfig(
                offline_mode=True,
                dry_run=True,
                skip_already_forecasted=True,
                reforecast_hours=168.0,
                state_file=str(state_path),
                audit_log_file=str(audit_path),
            )
            now = datetime(2026, 12, 27, 12, 0, tzinfo=timezone.utc)
            q_server_done = Question(
                question_id=101,
                post_id=201,
                title="Already forecasted server-side",
                question_type="binary",
                already_forecasted=True,
                latest_forecast_time="2026-12-27T08:00:00Z",
            )
            q_local_done = Question(
                question_id=102,
                post_id=202,
                title="Already forecasted local state",
                question_type="binary",
            )
            store = StateStore(state_path)
            store.record_forecast(102, 202, "binary", 0.55, submitted=True)

            bot = FutureEvalBot(cfg, state_store=store)
            summary = bot.run(questions=[q_server_done, q_local_done], now=now)
            self.assertEqual(summary.forecasted_count, 0)
            self.assertEqual(summary.skipped_count, 2)

    def test_spend_cap_aborts_before_overspend(self) -> None:
        guard = SpendGuard(max_spend_usd=0.50)
        with self.assertRaises(SpendCapExceededError):
            guard.check_reserve(0.51, label="over_cap")
        guard.record(0.40, 1000, 1000)
        with self.assertRaises(SpendCapExceededError):
            guard.check_reserve(0.15, label="cumulative_over_cap")

        with tempfile.TemporaryDirectory() as tmp:
            cfg = BotConfig(
                offline_mode=True,
                dry_run=True,
                max_spend_usd_per_run=0.50,
                state_file=str(Path(tmp) / "state.json"),
                audit_log_file=str(Path(tmp) / "audit.jsonl"),
            )
            forecaster = EnsembleForecaster([_RaisingSpendLLM(guard)])
            bot = FutureEvalBot(cfg, forecaster=forecaster, spend_guard=guard)
            qs = default_offline_questions()[:2]
            summary = bot.run(questions=qs)
            self.assertTrue(summary.spend_cap_triggered)
            self.assertEqual(summary.forecasted_count, 0)
            self.assertEqual(summary.failed_count, 1)  # broke immediately after 1st abort

    def test_all_garbage_llm_returns_error_not_crash(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = BotConfig(
                offline_mode=True,
                dry_run=True,
                state_file=str(Path(tmp) / "state.json"),
                audit_log_file=str(Path(tmp) / "audit.jsonl"),
            )
            bot = FutureEvalBot(cfg, forecaster=EnsembleForecaster([_GarbageLLM()]))
            summary = bot.run(questions=[default_offline_questions()[0]])
            self.assertEqual(summary.forecasted_count, 0)
            self.assertEqual(summary.failed_count, 1)

    def test_secret_redaction_in_logs_and_jsonl(self) -> None:
        # Build synthetic test tokens via concatenation so GitHub push-protection never flags fixtures
        fake_meta_tok = "meta_test_" + "secret_token_987654"
        fake_openai = "sk-" + "proj-" + "ABCDEFGHIJKLMNOPQRSTUV1234"
        fake_gemini = "AI" + "za" + "SyAbCdEfGhIjKlMnOpQrStUvWxYz123"
        fake_tavily = "tv" + "ly-" + "SuperSecretTavilyKey999999"
        msg = (
            f"Authorization: Token {fake_meta_tok}; "
            f"openai={fake_openai}; gemini={fake_gemini}; tavily={fake_tavily}"
        )
        scrubbed = redact_secrets(msg, extra_secrets=[fake_meta_tok])
        for secret in (fake_meta_tok, fake_openai, fake_gemini, fake_tavily):
            self.assertNotIn(secret, scrubbed)

        with tempfile.TemporaryDirectory() as tmp:
            audit_path = Path(tmp) / "audit.jsonl"
            logger = AuditLogger(audit_path, secrets=[fake_meta_tok])
            logger.log("error", detail=msg, nested={"auth": f"Bearer {fake_openai}"})
            raw_jsonl = audit_path.read_text(encoding="utf-8")
            for secret in (fake_meta_tok, fake_openai, fake_gemini, fake_tavily):
                self.assertNotIn(secret, raw_jsonl)
            parsed = json.loads(raw_jsonl.strip())
            self.assertEqual(parsed["event"], "error")

    def test_offline_mode_and_socket_block_guard(self) -> None:
        cfg = BotConfig(offline_mode=True)
        with self.assertRaises(OfflineModeError):
            cfg.assert_online_allowed("https://www.metaculus.com/api/posts/")

        orig_open = urllib.request.urlopen
        orig_conn = socket.socket.connect

        def _deny(*args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("NETWORK_BLOCKED_IN_TEST")

        urllib.request.urlopen = _deny  # type: ignore[assignment]
        socket.socket.connect = _deny  # type: ignore[method-assign]
        try:
            with tempfile.TemporaryDirectory() as tmp:
                cfg2 = BotConfig(
                    offline_mode=True,
                    dry_run=True,
                    state_file=str(Path(tmp) / "state.json"),
                    audit_log_file=str(Path(tmp) / "audit.jsonl"),
                )
                bot = FutureEvalBot(cfg2)
                summary = bot.run(questions=default_offline_questions())
                self.assertEqual(summary.forecasted_count, 5)
                self.assertEqual(summary.failed_count, 0)
        finally:
            urllib.request.urlopen = orig_open  # type: ignore[assignment]
            socket.socket.connect = orig_conn  # type: ignore[method-assign]


class TestEndToEndCLISmoke(unittest.TestCase):
    def test_cli_dry_run_offline_payloads_match_template_spec(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "state.json"
            audit_path = Path(tmp) / "audit.jsonl"
            out_json = Path(tmp) / "run_summary.json"
            env = {
                **os.environ,
                "PYTHONPATH": str(SRC_DIR),
                "OFFLINE_MODE": "true",
                "DRY_RUN": "true",
                "ENABLE_LIVE_SUBMIT": "false",
                "METACULUS_TOKEN": "dummy_test_secret_token_value_12345",
            }
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "futureeval_bot",
                    "--dry-run",
                    "--offline",
                    "--tournament",
                    "minibench",
                    "--max-questions",
                    "5",
                    "--state-file",
                    str(state_path),
                    "--audit-log",
                    str(audit_path),
                    "--output-json",
                    str(out_json),
                ],
                cwd=str(ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=f"stderr={proc.stderr}\nstdout={proc.stdout}")
            self.assertTrue(out_json.is_file())
            summary = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertTrue(summary["offline_mode"])
            self.assertTrue(summary["dry_run"])
            self.assertEqual(summary["forecasted_count"], 5)
            self.assertEqual(summary["submitted_count"], 0)
            self.assertEqual(summary["failed_count"], 0)
            self.assertEqual(summary["total_cost_usd"], 0.0)

            # Verify every generated API payload matches docs/template_notes.json verbatim
            notes = json.loads((ROOT / "docs" / "template_notes.json").read_text(encoding="utf-8"))
            q_spec = notes["question_types_and_cdf_spec"]
            bin_lo, bin_hi = q_spec["binary"]["api_hard_bounds"]
            min_step = q_spec["numeric"]["min_step_between_consecutive_points"]
            min_tail = q_spec["numeric"]["min_open_bound_tail_mass"]
            expected_schema_keys = set(notes["metaculus_api"]["endpoints"]["submit_forecast"]["body_schema"][0].keys())

            expected_by_qid = {q.question_id: q for q in default_offline_questions()}
            self.assertEqual(len(summary["payloads"]), 5)
            for payload in summary["payloads"]:
                self.assertEqual(set(payload.keys()), expected_schema_keys)
                self.assertEqual(payload["source"], "api")
                q = expected_by_qid[payload["question"]]
                if q.question_type == "binary":
                    p = payload["probability_yes"]
                    self.assertIsNotNone(p)
                    self.assertGreaterEqual(p, bin_lo)
                    self.assertLessEqual(p, bin_hi)
                    self.assertIsNone(payload["continuous_cdf"])
                    self.assertIsNone(payload["probability_yes_per_category"])
                elif q.question_type == "multiple_choice":
                    mc = payload["probability_yes_per_category"]
                    self.assertIsInstance(mc, dict)
                    validate_multiple_choice(mc, q.options)
                    self.assertIsNone(payload["probability_yes"])
                    self.assertIsNone(payload["continuous_cdf"])
                else:
                    cdf = payload["continuous_cdf"]
                    self.assertIsInstance(cdf, list)
                    expected_len = q.cdf_size if q.question_type == "discrete" else q_spec["numeric"]["default_cdf_size"]
                    validate_cdf(
                        cdf,
                        open_lower_bound=q.open_lower_bound,
                        open_upper_bound=q.open_upper_bound,
                        cdf_size=expected_len,
                        min_step=min_step,
                        open_bound_mass=min_tail,
                    )
                    self.assertIsNone(payload["probability_yes"])
                    self.assertIsNone(payload["probability_yes_per_category"])

            # Verify zero secret leakage in audit JSONL, stdout, stderr, and summary JSON
            for text in (proc.stdout, proc.stderr, out_json.read_text(encoding="utf-8"), audit_path.read_text(encoding="utf-8")):
                self.assertNotIn("dummy_test_secret_token_value_12345", text)

    def test_free_openrouter_models_cost_zero(self) -> None:
        self.assertEqual(estimate_cost_usd("nvidia/nemotron-3-ultra-550b-a55b:free", 10000, 2000), 0.0)
        self.assertEqual(estimate_cost_usd("openrouter/free", 10000, 2000), 0.0)
        self.assertEqual(estimate_cost_usd("z-ai/glm-5.3:free", 10000, 2000), 0.0)
        self.assertGreater(estimate_cost_usd("openai/gpt-4.1", 10000, 2000), 0.0)

    def test_openai_compat_reasoning_fallback(self) -> None:
        cfg = BotConfig(offline_mode=False, dry_run=True)
        guard = SpendGuard(0.05)

        def fake_post(url: str, headers: dict[str, str], body: bytes, timeout: float) -> tuple[int, str]:
            payload = {
                "choices": [
                    {
                        "message": {
                            "content": "",
                            "reasoning": '{"percentiles": {"10": 3, "50": 8, "90": 13}, "confidence": 0.6}',
                        }
                    }
                ],
                "usage": {"prompt_tokens": 200, "completion_tokens": 100},
            }
            return 200, json.dumps(payload)

        prov = OpenAICompatibleProvider(
            config=cfg,
            base_url="https://openrouter.ai/api/v1",
            api_key="test-key",
            model_name="openrouter/free",
            spend_guard=guard,
            post_fn=fake_post,
        )
        resp = prov.complete("test prompt")
        pcts, conf, _, _ = parse_numeric_response(resp.text)
        self.assertEqual(pcts[10.0], 3.0)
        self.assertEqual(pcts[50.0], 8.0)
        self.assertEqual(pcts[90.0], 13.0)
        self.assertAlmostEqual(conf, 0.6)
        self.assertEqual(resp.cost_usd, 0.0)

    def test_parse_numeric_units_and_top_level_keys(self) -> None:
        raw_units = '{"percentiles": {"p10": "4 members", "p50": "8 members", "p90": "$1,200.5"}, "confidence": 0.7}'
        pcts, conf, _, _ = parse_numeric_response(raw_units)
        self.assertEqual(pcts[10.0], 4.0)
        self.assertEqual(pcts[50.0], 8.0)
        self.assertEqual(pcts[90.0], 1200.5)
        self.assertAlmostEqual(conf, 0.7)

        raw_top = '{"10": 2, "50": 6, "90": 11, "confidence": 0.5}'
        pcts_top, _, _, _ = parse_numeric_response(raw_top)
        self.assertEqual(pcts_top[10.0], 2.0)
        self.assertEqual(pcts_top[50.0], 6.0)
        self.assertEqual(pcts_top[90.0], 11.0)

    def test_fallback_mode_single_call_and_failover(self) -> None:
        calls: list[str] = []

        class _CountingLLM:
            def __init__(self, model_name: str, fail_msg: str | None = None) -> None:
                self.model_name = model_name
                self.fail_msg = fail_msg

            def complete(self, prompt: str, *, max_tokens: int = 2400, temperature: float = 0.3) -> LLMResponse:
                calls.append(self.model_name)
                if self.fail_msg:
                    raise RuntimeError(self.fail_msg)
                return LLMResponse(text='{"probability": 0.62, "base_rate": 0.50, "confidence": 0.7}', model=self.model_name)

        q = default_offline_questions()[0]
        # 1) First provider succeeds -> stops after 1 call
        fc1 = EnsembleForecaster([_CountingLLM("p1"), _CountingLLM("p2"), _CountingLLM("p3")], mode="fallback")
        res1 = fc1.forecast(q)
        self.assertEqual(calls, ["p1"])
        self.assertEqual(len(res1.model_forecasts), 1)

        # 2) First provider 429s -> fails over to p2 and stops before p3
        calls.clear()
        fc2 = EnsembleForecaster(
            [_CountingLLM("p1", "HTTP 429"), _CountingLLM("p2"), _CountingLLM("p3")],
            mode="fallback",
        )
        res2 = fc2.forecast(q)
        self.assertEqual(calls, ["p1", "p2"])
        self.assertEqual(len(res2.model_forecasts), 1)
        self.assertEqual(res2.model_forecasts[0].model_name, "p2")

    def test_retry_stops_on_free_daily_quota_429(self) -> None:
        attempts = {"n": 0}

        def fn() -> tuple[int, str]:
            attempts["n"] += 1
            return 429, '{"error":{"message":"Rate limit exceeded: free-models-per-day"}}'

        sleeps: list[float] = []
        status, _ = execute_with_retry(fn, max_retries=3, base_delay_seconds=1.0, sleep_fn=sleeps.append)
        self.assertEqual(status, 429)
        self.assertEqual(attempts["n"], 1)
        self.assertEqual(sleeps, [])

    def test_parse_mc_fuzzy_and_numeric_markdown(self) -> None:
        options = ["Option A (Alpha)", "Option B - Beta", "Other"]
        mc_text = (
            '{"option_probabilities": {"option a alpha": 0.5, "Option B Beta": 0.3, "other": 0.2}, '
            '"base_rate_options": {"option a alpha": 0.4, "option b beta": 0.4, "other": 0.2}, '
            '"confidence": 0.65}'
        )
        probs, br, conf, _, _ = parse_multiple_choice_response(mc_text, options)
        self.assertAlmostEqual(probs["Option A (Alpha)"], 0.5)
        self.assertAlmostEqual(probs["Option B - Beta"], 0.3)
        self.assertAlmostEqual(probs["Other"], 0.2)
        self.assertIsNotNone(br)
        self.assertAlmostEqual(conf, 0.65)

        md_num = "Estimates:\n- **10th percentile**: $62.5\n- **50%**: 71\n- **90%**: 84\n"
        pcts, _, _, warns = parse_numeric_response(md_num)
        self.assertEqual(pcts[10.0], 62.5)
        self.assertEqual(pcts[50.0], 71.0)
        self.assertEqual(pcts[90.0], 84.0)
        self.assertIn("used_regex_percentile_fallback", warns)


if __name__ == "__main__":
    unittest.main()
