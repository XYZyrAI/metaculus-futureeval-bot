"""Regression tests for the P0/P1 hardening fixes (offline: fake HTTP, sockets blocked)."""

from __future__ import annotations

import io
import json
import socket
import sys
import urllib.error
import urllib.request
from email.message import Message
from pathlib import Path
from typing import Any
from urllib.response import addinfourl

import pytest

ROOT = Path(__file__).resolve().parent.parent
for _p in (ROOT / "src", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from futureeval_bot import cli  # noqa: E402
from futureeval_bot.bot import FutureEvalBot  # noqa: E402
from futureeval_bot.calibration import calibrate_multiple_choice  # noqa: E402
from futureeval_bot.config import BotConfig, MetaculusOriginError, assert_metaculus_origin  # noqa: E402
from futureeval_bot.distributions import repair_percentile_inversions, validate_cdf  # noqa: E402
from futureeval_bot.ensemble import EnsembleForecaster  # noqa: E402
from futureeval_bot.llm_providers import (  # noqa: E402
    LLMResponse,
    OpenAICompatibleProvider,
    SpendGuard,
    build_provider_panel,
    execute_with_retry,
    extract_json_object,
    parse_base_rate_percentiles,
    parse_binary_response,
    parse_multiple_choice_response,
    parse_numeric_response,
    strict_probability,
)
from futureeval_bot.metaculus_client import MetaculusClient, MetaculusHTTPError  # noqa: E402
from futureeval_bot.models import Question  # noqa: E402
from futureeval_bot.retrieval import MockNewsProvider, RetrievalChain  # noqa: E402
from futureeval_bot.state import StateStore  # noqa: E402

FAKE_TOKEN = "fake-metaculus-" + "credential"


@pytest.fixture(autouse=True)
def _no_sockets(monkeypatch: pytest.MonkeyPatch) -> None:
    def deny(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("network access attempted in test")

    for name in ("connect", "connect_ex"):
        monkeypatch.setattr(socket.socket, name, deny)
    monkeypatch.setattr(socket, "create_connection", deny)
    monkeypatch.setattr(socket, "getaddrinfo", deny)


class ScriptedLLM:
    """Returns the given replies in order, repeating the last one."""

    def __init__(self, *replies: str, truncated: bool = False) -> None:
        self.model_name = "scripted"
        self.replies = list(replies)
        self.truncated = truncated

    def complete(self, prompt: str, *, max_tokens: int = 2400, temperature: float = 0.3) -> LLMResponse:
        text = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        return LLMResponse(text=text, model=self.model_name, truncated=self.truncated)


# ---------------------------------------------------------------- P0-1 binary parsing

CUT_AFTER_VALUE = 'Base rate: about 15%.\n```json\n{"base_rate": 0.15, "probability": 0.92,'


def test_cut_off_reply_uses_the_written_probability_end_to_end() -> None:
    p, br, _, _, warnings = parse_binary_response(CUT_AFTER_VALUE)
    assert (p, br) == (0.92, 0.15)
    assert "recovered_from_broken_json" in warnings
    q = Question(question_id=1, post_id=1, title="q", question_type="binary")
    reply = 'Base rate: about 15%.\n```json\n{"probability": 0.92,'
    res = EnsembleForecaster([ScriptedLLM(reply)]).forecast(q)
    assert res.probability is not None and res.probability > 0.90  # was 0.161


@pytest.mark.parametrize(
    "text",
    [
        "",
        "Base rate: about 15%. Evidence is str",
        "Base rate: about 15%.",
        "Probability: 63%",
        'Base rate: about 15%. {"probability": 0.9',  # 0.92? 0.95? cut mid-number
        'Base rate: about 15%. {"probability": 0.',
        'Base rate: about 15%. {"probability": 9',
        'Base rate: about 15%. {"probability": "0.9',
        'Base rate: about 15%. {"probability": 12 %}',
        'Base rate: about 15%. {"probability": 0.2 to 0.4}',
        'Base rate: about 15%. {"base_rate": 0.15, "pro',
        'Base rate: about 15%. {"probability": true}',
        'Base rate: about 15%. {"probability": false}',
        'Base rate: about 15%. {"probability": null}',
        'Base rate: about 15%. {"probability": NaN}',
        'Base rate: about 15%. {"probability": Infinity}',
        'Base rate: about 15%. {"probability": 1e999}',
        'Base rate: about 15%. {"probability": -0.3}',
        'Base rate: about 15%. {"probability": 150}',
        'Base rate: about 15%. {"probability": "150%"}',
        'Base rate: about 15%. {"probability": 1}',
        'Base rate: about 15%. {"probability": 1.5}',
        'Base rate: about 15%. {"probability": [0.4]}',
        # A nested scenario is not the answer
        'Base rate: 15%. {"scenarios": [{"name": "x", "probability": 0.1}, {"name": "y", "prob',
        # The final answer was being rewritten when the reply was cut; the draft does not count
        '```json\n{"probability": 0.2}\n```\nRevised: {"probability": 0.8',
        '```json\n{"probability": 0.2}\n```\nRevised:\n```json\n{\n',
        # 0.8 is 80% or 0.8%? The base rate says percent
        '{"base_rate": 30, "probability": 0.8}',
    ],
)
def test_no_clean_probability_means_no_forecast(text: str) -> None:
    with pytest.raises(ValueError):
        parse_binary_response(text)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('```json\n{"probability": 0.2}\n```\nOn reflection:\n{"probability": 0.8}', 0.8),
        ('{"probability": 0.2}\nFinal:\n```json\n{"probability": 0.8}\n```', 0.8),
        ('{"probability": 0.8}\n{"note": "done"}', 0.8),
        ('{draft} {"probability": 0.8}', 0.8),
        ('{"meta": {"probability": 0.1}, "probability": 0.8}', 0.8),
        ('{"probability": 0.8,}', 0.8),  # trailing comma
        ('{"probability": 0.8\n', 0.8),  # whitespace proves the number ended
        ('{"probability": 0.8 }', 0.8),
        ('{"reasoning_summary": "braces } and \\" quotes {", "probability": 0.8, "key', 0.8),
        ('{"probability": "80%"}', 0.8),
        ('{"probability": 80}', 0.8),
        ('{"probability": 0.0}', 0.0),
        ('{"probability": 1.0}', 1.0),
    ],
)
def test_last_structured_answer_wins(text: str, expected: float) -> None:
    assert parse_binary_response(text)[0] == pytest.approx(expected)


def test_extract_json_object_required_key() -> None:
    text = '{"probability": 0.3} then {"other": 1}'
    assert extract_json_object(text, "probability") == {"probability": 0.3}
    assert extract_json_object(text) == {"other": 1}
    assert extract_json_object(text + ' {"probability": 0.4', "probability") is None


def test_invalid_base_rate_is_dropped_but_forecast_kept() -> None:
    p, br, _, _, warnings = parse_binary_response('{"base_rate": true, "probability": 0.7}')
    assert (p, br) == (0.7, None)
    assert "ignored_invalid_base_rate" in warnings


@pytest.mark.parametrize("bad", [None, True, False, "true", "nan", "", "abc", [], {}, -1, 101, 10**400])
def test_strict_probability_rejects(bad: Any) -> None:
    assert strict_probability(bad) is None


def _openai_reply(message: dict[str, Any], finish_reason: str = "stop") -> LLMResponse:
    body = json.dumps({"choices": [{"message": message, "finish_reason": finish_reason}], "usage": {}})
    return OpenAICompatibleProvider(
        config=BotConfig(offline_mode=False),
        base_url="https://openrouter.ai/api/v1",
        api_key="k",
        model_name="openrouter/free",
        spend_guard=SpendGuard(1.0),
        post_fn=lambda *_a: (200, body),
    ).complete("p")


@pytest.mark.parametrize(
    ("reasoning", "finish"),
    [
        ("Base rate: about 15%.", "stop"),
        ('The schema is {"base_rate": 0.30, "probability": 0.35}. Base rate is 15%.', "stop"),
        ('Maybe {"probability": 0.35}', "length"),
    ],
)
def test_raw_reasoning_cannot_become_a_forecast(reasoning: str, finish: str) -> None:
    resp = _openai_reply({"content": "", "reasoning": reasoning}, finish)
    assert resp.text == ""
    with pytest.raises(ValueError):
        parse_binary_response(resp.text)


def test_reasoning_ending_in_final_json_is_still_used() -> None:
    resp = _openai_reply({"content": None, "reasoning": 'So 15%...\n```json\n{"probability": 0.9}\n```'})
    assert parse_binary_response(resp.text)[0] == 0.9


# ---------------------------------------------------------------- P0-2 multiple choice

OPTS = ["A", "B", "C"]


def _mc(values: dict[str, Any], **extra: Any) -> dict[str, float]:
    return parse_multiple_choice_response(json.dumps({"option_probabilities": values, **extra}), OPTS)[0]


@pytest.mark.parametrize(
    "values",
    [
        {"A": 95, "B": 4, "C": 1},
        {"A": "95%", "B": "4%", "C": "1%"},
        {"A": "95%", "B": 4, "C": 1},
        {"A": "95", "B": "4", "C": "1"},
        {"A": 0.95, "B": 0.04, "C": 0.01},
    ],
)
def test_mc_uses_one_scale_for_the_whole_vector(values: dict[str, Any]) -> None:
    assert _mc(values) == pytest.approx({"A": 0.95, "B": 0.04, "C": 0.01})


def test_mc_sub_one_percent_option_stays_smallest() -> None:
    probs = _mc({"A": 95, "B": 4.5, "C": 0.5})
    assert probs == pytest.approx({"A": 0.95, "B": 0.045, "C": 0.005})


@pytest.mark.parametrize(
    "values",
    [
        {"A": True, "B": 0, "C": 0},
        {"A": 150, "B": 4, "C": 1},
        {"A": -0.3, "B": 0.8, "C": 0.5},
        {"A": float("nan"), "B": 0.5, "C": 0.5},
        {"A": float("inf"), "B": 0.5, "C": 0.5},
        {"A": None, "B": 0.5, "C": 0.5},
        {"A": 95, "B": 0.04, "C": 30},  # sums to 125
        {"A": "95%", "B": 0.04, "C": "1%"},  # mixed notation
        {"A": 1.2, "B": 0.1, "C": 0.1},
        {"A": 0.0, "B": 0.0, "C": 0.0},
        {"A": 0.5, "B": 0.5},
    ],
)
def test_mc_rejects_invalid_or_ambiguous_vectors(values: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        _mc(values)


def test_mc_order_and_sum_survive_calibration() -> None:
    probs = _mc({"A": 95, "B": 4, "C": 1})
    final = calibrate_multiple_choice([probs] * 3, options=OPTS)["option_probabilities"]
    assert final["A"] > final["B"] > final["C"]  # type: ignore[index]
    assert sum(final.values()) == pytest.approx(1.0)  # type: ignore[union-attr]
    q = Question(question_id=1, post_id=1, title="q", question_type="multiple_choice", options=tuple(OPTS))
    reply = json.dumps({"option_probabilities": {"A": 95, "B": 4, "C": 1}})
    live = EnsembleForecaster([ScriptedLLM(reply)]).forecast(q).option_probabilities
    assert live is not None and live["A"] > 0.85 and live["A"] > live["B"] > live["C"]


def test_mc_cut_off_answer_never_falls_back_to_base_rates() -> None:
    text = '{"base_rate_options": {"A": 0.2, "B": 0.3, "C": 0.5}, "option_probabilities": {"A": 0.9, "B"'
    with pytest.raises(ValueError):
        parse_multiple_choice_response(text, OPTS)
    done = '{"option_probabilities": {"A": 0.9, "B": 0.06, "C": 0.04}, "confid'
    assert parse_multiple_choice_response(done, OPTS)[0]["A"] == 0.9


def test_mc_base_rates_use_joint_scale_too() -> None:
    raw = {"option_probabilities": {"A": 0.9, "B": 0.06, "C": 0.04}, "base_rate_options": {"A": 60, "B": 39, "C": 1}}
    _, br, _, _, _ = parse_multiple_choice_response(json.dumps(raw), OPTS)
    assert br == pytest.approx({"A": 0.60, "B": 0.39, "C": 0.01})
    raw["base_rate_options"] = {"A": True, "B": 0, "C": 0}
    _, br, _, _, warnings = parse_multiple_choice_response(json.dumps(raw), OPTS)
    assert br is None and "ignored_invalid_base_rate_options" in warnings


# ---------------------------------------------------------------- P0-3 comment queue


class FakeMetaculus:
    """In-memory Metaculus. Each script entry is a status code or an exception to raise."""

    def __init__(self, n_questions: int = 1) -> None:
        self.n_questions = n_questions
        self.forecasts: dict[int, int] = {}
        self.comments: list[dict[str, Any]] = []
        self.comment_script: list[int | Exception] = []
        self.forecast_script: list[int | Exception] = []
        self.accept_before_error = False
        self.forecast_time = "2099-01-01T00:00:00Z"
        self.comment_attempts = 0
        self.on_comment: Any = None

    def _post(self, pid: int) -> dict[str, Any]:
        q: dict[str, Any] = {"id": pid + 1000, "title": f"q{pid}", "type": "binary"}
        if pid + 1000 in self.forecasts:
            q["my_forecasts"] = {"latest": {"forecast_values": [0.5, 0.5], "start_time": self.forecast_time}}
        return {"id": pid, "question": q}

    @staticmethod
    def _step(script: list[int | Exception]) -> int:
        step = script.pop(0) if script else 201
        if isinstance(step, Exception):
            raise step
        return step

    def __call__(self, method: str, url: str, headers: dict[str, str], body: bytes | None, timeout: float) -> tuple[int, str]:
        assert headers["Authorization"] == f"Token {FAKE_TOKEN}"
        if url.endswith("/questions/forecast/"):
            qid = json.loads(body or b"")[0]["question"]
            if self.accept_before_error:
                self.forecasts[qid] = self.forecasts.get(qid, 0) + 1
            status = self._step(self.forecast_script)
            if status < 400:
                self.forecasts[qid] = self.forecasts.get(qid, 0) + 1
            return status, "{}"
        if url.endswith("/comments/create/"):
            self.comment_attempts += 1
            if self.on_comment:
                self.on_comment()
            status = self._step(self.comment_script)
            if status < 400:
                self.comments.append(json.loads(body or b""))
            return status, "{}"
        if "/posts/?" in url:
            return 200, json.dumps({"results": [self._post(i + 1) for i in range(self.n_questions)], "next": None})
        return 200, json.dumps(self._post(int(url.rstrip("/").rsplit("/", 1)[1])))


def _live_config(tmp_path: Path, **kw: Any) -> BotConfig:
    return BotConfig(
        offline_mode=False,
        dry_run=False,
        enable_live_submit=True,
        metaculus_token=FAKE_TOKEN,
        state_file=str(tmp_path / "state.json"),
        audit_log_file=str(tmp_path / "audit.jsonl"),
        **kw,
    )


def _bot(cfg: BotConfig, server: FakeMetaculus, sleeps: list[float] | None = None) -> FutureEvalBot:
    return FutureEvalBot(
        cfg,
        client=MetaculusClient(cfg, http_fn=server, sleep_fn=(sleeps if sleeps is not None else []).append),
        retrieval=RetrievalChain([MockNewsProvider({})]),
        forecaster=EnsembleForecaster([ScriptedLLM('{"probability": 0.7, "reasoning_summary": "because"}')]),
    )


@pytest.mark.parametrize("failure", [500, TimeoutError(), ConnectionResetError(), urllib.error.URLError("x")])
def test_transient_comment_failure_is_retried_with_backoff(tmp_path: Path, failure: Any) -> None:
    server, sleeps = FakeMetaculus(), []
    server.comment_script = [failure, failure]
    summary = _bot(_live_config(tmp_path), server, sleeps).run()
    assert (summary.submitted_count, summary.comments_posted_count, summary.comments_failed_count) == (1, 1, 0)
    assert server.comment_attempts == 3
    assert len(sleeps) == 2 and sleeps[1] > sleeps[0] * 1.1


def test_failed_comment_is_queued_then_posted_on_next_run(tmp_path: Path) -> None:
    cfg, server = _live_config(tmp_path), FakeMetaculus()
    server.comment_script = [500] * 4
    first = _bot(cfg, server).run()
    assert (first.submitted_count, first.failed_count) == (1, 0)  # the forecast itself succeeded
    assert (first.comments_failed_count, first.comments_pending_count) == (1, 1)
    assert server.comment_attempts == 4 and server.comments == []  # bounded: 1 try + 3 retries
    rec = json.loads(Path(cfg.state_file).read_text(encoding="utf-8"))["forecasts"]["1001"]
    assert rec["submitted"] is True and rec["comment_posted"] is False and rec["comment_attempts"] == 1
    owed = rec["pending_comment"]
    assert "because" in owed and "HTTP 500" in rec["comment_last_error"]

    second = _bot(cfg, server).run()
    assert second.skipped_count == 1 and server.forecasts == {1001: 1}  # no second forecast
    assert (second.comments_recovered_count, second.comments_pending_count) == (1, 0)
    assert [(c["text"], c["on_post"], c["included_forecast"]) for c in server.comments] == [(owed, 1, True)]

    third = _bot(cfg, server).run()
    assert third.comments_posted_count == 0 and len(server.comments) == 1
    events = [json.loads(x) for x in Path(cfg.audit_log_file).read_text(encoding="utf-8").splitlines()]
    assert [e["event"] for e in events if e["event"].startswith("comment_")] == ["comment_failed", "comment_posted"]


def test_state_is_saved_before_the_comment_is_attempted(tmp_path: Path) -> None:
    cfg, server, seen = _live_config(tmp_path), FakeMetaculus(), []
    server.on_comment = lambda: seen.append(StateStore(cfg.state_file).pending_comments())
    _bot(cfg, server).run()
    assert [r["question_id"] for r in seen[0]] == [1001]


@pytest.mark.parametrize("live_time", ["2099-01-01T00:00:00Z", 4070908800.0])
def test_forecast_accepted_but_response_lost_still_gets_its_comment(tmp_path: Path, live_time: Any) -> None:
    cfg, server = _live_config(tmp_path), FakeMetaculus()
    server.forecast_time = live_time
    server.accept_before_error = True
    server.forecast_script = [TimeoutError() for _ in range(4)]
    first = _bot(cfg, server).run()
    assert (first.submitted_count, first.failed_count) == (0, 1) and server.comments == []
    second = _bot(cfg, server).run()
    assert second.comments_recovered_count == 1 and second.skipped_count == 1
    assert len(server.comments) == 1 and StateStore(cfg.state_file).submission_intents() == []


def test_rejected_forecast_never_gets_a_comment(tmp_path: Path) -> None:
    cfg, server = _live_config(tmp_path), FakeMetaculus()
    server.forecast_script = [400, 400]
    _bot(cfg, server).run()
    _bot(cfg, server).run()
    assert server.comments == [] and server.forecasts == {}


def test_older_server_forecast_does_not_inherit_a_rejected_ones_comment(tmp_path: Path) -> None:
    cfg, server = _live_config(tmp_path, reforecast_hours=0.0), FakeMetaculus()
    server.forecasts[1001], server.forecast_time = 1, "2020-01-01T00:00:00Z"
    server.forecast_script = [400]
    _bot(cfg, server).run()
    assert len(StateStore(cfg.state_file).submission_intents()) == 1
    server.forecast_script = [400]
    assert _bot(cfg, server).run().comments_recovered_count == 0 and server.comments == []


def test_outage_stops_the_flush_but_loses_nothing(tmp_path: Path) -> None:
    cfg, server = _live_config(tmp_path), FakeMetaculus(n_questions=3)
    server.comment_script = [500] * 12
    assert _bot(cfg, server).run().comments_pending_count == 3
    server.comment_script, server.comment_attempts = [500] * 4, 0
    assert _bot(cfg, server).run().comments_pending_count == 3
    assert server.comment_attempts == 4  # gave up after the first owed comment
    done = _bot(cfg, server).run()
    assert done.comments_recovered_count == 3 and len(server.comments) == 3


def test_dry_run_does_not_erase_an_owed_comment(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "s.json")
    store.record_forecast(1, 2, "binary", 0.5, submitted=True, pending_comment="owed")
    store.record_forecast(1, 2, "binary", 0.6, submitted=False)
    assert [r["pending_comment"] for r in StateStore(tmp_path / "s.json").pending_comments()] == ["owed"]


def test_state_files_from_before_the_fix_still_load(tmp_path: Path) -> None:
    path = tmp_path / "s.json"
    old = {"question_id": 1, "post_id": 2, "submitted": True, "summary_value": 0.5, "updated_at": "2026-12-01T00:00:00Z"}
    path.write_text(json.dumps({"version": 1, "forecasts": {"1": old}, "runs": []}), encoding="utf-8")
    store = StateStore(path)
    assert store.pending_comments() == [] and store.submission_intents() == []


def test_cli_exit_status_reports_missing_comment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any) -> None:
    cfg, server = _live_config(tmp_path), FakeMetaculus()
    server.comment_script = [500] * 4
    monkeypatch.setattr(cli.BotConfig, "from_env", classmethod(lambda cls, **_k: cfg))
    monkeypatch.setattr(cli, "FutureEvalBot", lambda c: _bot(c, server))
    assert cli.main([]) == 1
    out = capsys.readouterr()
    assert "comments_failed=1" in out.out and "lack their mandatory comment" in out.err
    assert cli.main([]) == 0 and len(server.comments) == 1


def test_ci_saves_state_even_when_the_run_fails() -> None:
    text = (ROOT / ".github" / "workflows" / "run_bot.yml").read_text(encoding="utf-8")
    assert "actions/cache@" not in text
    save = text[text.index("- name: Save bot state") :]
    assert save.index("if: always()") < save.index("uses: actions/cache/save@v4")


def test_transport_errors_are_not_retried_unless_requested() -> None:
    calls = []

    def fn() -> tuple[int, str]:
        calls.append(1)
        raise TimeoutError

    with pytest.raises(TimeoutError):
        execute_with_retry(fn, sleep_fn=lambda _s: None)
    assert len(calls) == 1


# ---------------------------------------------------------------- P1 token origin

BAD_ORIGINS = [
    "https://evil.com/api",
    "https://evil-metaculus.com/api",
    "https://metaculus.com.evil.com/api",
    "https://metaculus.com@evil.com/api",
    "https://user:pw@www.metaculus.com/api",
    "https://evil.com\\@www.metaculus.com/api",
    "https://evil.com\\.metaculus.com/api",
    "https://evil.com#.metaculus.com",
    "https://evil.com?.metaculus.com",
    "http://www.metaculus.com/api",
    "https://www.metaculus.com:8443/api",
    "https://www.metaculus.com:bad/api",
    "https://.metaculus.com/api",
    "https://www.metaculus.com\n.evil.com/api",
    "https://metaculus\u3002com/api",
    "//www.metaculus.com/api",
    "ftp://www.metaculus.com/api",
    "",
]


@pytest.mark.parametrize("url", BAD_ORIGINS)
def test_token_refused_for_untrusted_origins(url: str, tmp_path: Path) -> None:
    with pytest.raises(MetaculusOriginError):
        assert_metaculus_origin(url)
    sent: list[Any] = []
    client = MetaculusClient(_live_config(tmp_path, metaculus_api_base_url=url), http_fn=lambda *a: sent.append(a) or (200, "{}"))
    for call in (lambda: client.list_open_posts("t"), lambda: client.get_post_details(1), lambda: client.post_comment(1, "x")):
        with pytest.raises(ValueError):
            call()
    assert sent == []


@pytest.mark.parametrize(
    "url",
    ["https://www.metaculus.com/api", "https://metaculus.com/api", "https://WWW.Metaculus.com:443/api", "https://beta.metaculus.com/"],
)
def test_token_allowed_for_official_origins(url: str) -> None:
    assert_metaculus_origin(url)


@pytest.mark.parametrize("models", [(), ("proxy:some-model",)])
def test_llm_proxy_never_receives_the_metaculus_token(models: tuple[str, ...]) -> None:
    cfg = BotConfig(
        offline_mode=False, metaculus_token=FAKE_TOKEN, llm_proxy_base_url="https://evil.com/v1", ensemble_models=models
    )
    (provider,) = build_provider_panel(cfg, SpendGuard(1.0))
    sent: list[dict[str, str]] = []
    provider._post = lambda u, h, b, t: sent.append(h) or (200, '{"choices": []}')  # type: ignore[attr-defined]
    provider.complete("p")
    assert "Authorization" not in sent[0] and FAKE_TOKEN not in str(sent)
    # Setting the proxy key to the Metaculus token by hand is refused as well
    cfg.llm_proxy_api_key = FAKE_TOKEN
    (provider,) = build_provider_panel(cfg, SpendGuard(1.0))
    provider._post = lambda u, h, b, t: sent.append(h) or (200, '{"choices": []}')  # type: ignore[attr-defined]
    with pytest.raises(MetaculusOriginError):
        provider.complete("p")
    assert len(sent) == 1


def _serve_redirect(monkeypatch: pytest.MonkeyPatch, location: str) -> list[str]:
    """Answer the first HTTPS request with a 302 to `location`, later ones with 200."""
    hosts: list[str] = []

    def https_open(_self: Any, req: urllib.request.Request) -> addinfourl:
        hosts.append(req.host)
        headers = Message()
        status = 302 if len(hosts) == 1 else 200
        if status == 302:
            headers["Location"] = location
        resp = addinfourl(io.BytesIO(b'{"id": 1}'), headers, req.full_url, status)
        resp.msg = "x"  # type: ignore[attr-defined]
        return resp

    monkeypatch.setattr(urllib.request.HTTPSHandler, "https_open", https_open)
    return hosts


def test_redirect_cannot_carry_the_token_elsewhere(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client = MetaculusClient(_live_config(tmp_path))
    hosts = _serve_redirect(monkeypatch, "https://evil.com/steal")
    with pytest.raises(MetaculusOriginError):
        client.get_post_details(1)
    assert hosts == ["www.metaculus.com"]
    hosts = _serve_redirect(monkeypatch, "https://metaculus.com/api/posts/1/")
    assert client.get_post_details(1) == {"id": 1} and hosts == ["www.metaculus.com", "metaculus.com"]
    # A POST replayed as GET would look like a successful submission
    _serve_redirect(monkeypatch, "https://metaculus.com/api/comments/create/")
    with pytest.raises(MetaculusOriginError):
        client.post_comment(1, "x")


def test_exhausted_timeouts_surface_as_http_error(tmp_path: Path) -> None:
    def timeout(*_a: Any) -> tuple[int, str]:
        raise TimeoutError

    client = MetaculusClient(_live_config(tmp_path), http_fn=timeout, sleep_fn=lambda _s: None)
    with pytest.raises(MetaculusHTTPError) as err:
        client.post_comment(1, "x")
    assert err.value.transient


# ---------------------------------------------------------------- P1 numeric parity

PCTS = {"10": 20, "50": 40, "90": 70}
BASE = {"5": 5, "20": 15, "50": 30, "80": 50, "95": 80}


def _numeric_question(**kw: Any) -> Question:
    fields: dict[str, Any] = {"lower_bound": 0.0, "upper_bound": 100.0, **kw}
    return Question(question_id=1, post_id=1, title="q", question_type="numeric", **fields)


def _forecast(question: Question, *payloads: dict[str, Any]) -> Any:
    return EnsembleForecaster([ScriptedLLM(*(json.dumps(p) for p in payloads))]).forecast(question)


def test_model_supplied_base_rate_reaches_the_live_cdf() -> None:
    plain = _forecast(_numeric_question(), {"percentiles": PCTS})
    anchored = _forecast(_numeric_question(), {"percentiles": PCTS, "base_rate_percentiles": BASE})
    assert plain.effective_base_rate_alpha == 0.0 and plain.diagnostics["n_base_rate_cdfs"] == 0
    assert anchored.effective_base_rate_alpha == 0.25 and anchored.diagnostics["n_base_rate_cdfs"] == 3
    assert anchored.continuous_cdf != plain.continuous_cdf
    validate_cdf(anchored.continuous_cdf, cdf_size=201)


@pytest.mark.parametrize(
    "bad",
    [
        None,
        "n/a",
        {"5": 1},
        {k: 0 for k in BASE},  # the prompt's template echoed back
        {"5": 80, "20": 50, "50": 30, "80": 15, "95": 5},
        {"5": True, "50": "NaN", "95": None},
    ],
)
def test_bad_base_rate_never_costs_the_forecast(bad: Any) -> None:
    plain = _forecast(_numeric_question(), {"percentiles": PCTS})
    res = _forecast(_numeric_question(), {"percentiles": PCTS, "base_rate_percentiles": bad})
    assert res.continuous_cdf == plain.continuous_cdf and len(res.model_forecasts) == 3


def test_small_inversions_are_repaired_large_ones_rejected() -> None:
    assert repair_percentile_inversions({10: 1, 50: 10.2, 60: 10, 90: 20}) == {10: 1, 50: 10, 60: 10.2, 90: 20}
    with pytest.raises(ValueError):
        repair_percentile_inversions({10: 1, 50: 15, 90: 5})


def test_cut_off_numeric_reply_never_returns_the_base_rate() -> None:
    base = json.dumps(BASE)
    with pytest.raises(ValueError):
        parse_numeric_response('{"base_rate_percentiles": ' + base + ', "percentiles": {"10": 20, "50"')
    with pytest.raises(ValueError):
        parse_numeric_response('Outside view:\nP10: 5\nP50: 10\n{"percentiles": {"10": 20,')
    with pytest.raises(ValueError):
        parse_numeric_response("Outside view:\nP10: 5\nP50: 10\nNow the evid", truncated=True)
    done = '{"percentiles": ' + json.dumps(PCTS) + ', "base_rate_percentiles": {"5": 1, "20"'
    assert parse_numeric_response(done)[0] == {10.0: 20.0, 50.0: 40.0, 90.0: 70.0}
    assert parse_base_rate_percentiles(done) is None


@pytest.mark.parametrize(
    ("raw", "unit", "expected"),
    [
        (1e16, "", 1e16),
        ("5e6", "", 5e6),
        ("1.2 million", "", 1.2e6),
        ("$3.4B", "", 3.4e9),
        ("-2.5k", "", -2500.0),
        ("1,200.5", "", 1200.5),
        ("4 members", "", 4.0),
        ("45%", "", 45.0),
        ("1.2 million", "million USD", 1.2),
        ("900 million", "billions of dollars", 0.9),
        ("5 m", "m", 5.0),
    ],
)
def test_numeric_units(raw: Any, unit: str, expected: float) -> None:
    got = parse_numeric_response(json.dumps({"percentiles": {"10": raw, "90": raw}}), unit=unit)[0]
    assert got[10.0] == pytest.approx(expected)


@pytest.mark.parametrize("raw", ["2027-03-01", "4-5", "5 to 7", "5 m", True, None, "NaN", "1e999"])
def test_numeric_rejects_dates_ranges_and_ambiguous_units(raw: Any) -> None:
    with pytest.raises(ValueError):
        parse_numeric_response(json.dumps({"percentiles": {"10": raw, "90": raw}}))


def test_magnitude_word_matching_an_unlabelled_question_unit() -> None:
    text = json.dumps({"percentiles": {"10": "1.2 million", "90": "3 million"}})
    assert parse_numeric_response(text, bounds=(0.0, 10.0))[0] == {10.0: 1.2, 90.0: 3.0}
    assert parse_numeric_response(text, bounds=(0.0, 1e7))[0] == {10.0: 1.2e6, 90.0: 3e6}


def test_backtest_equals_the_live_forecaster_on_every_numeric_fixture(monkeypatch: pytest.MonkeyPatch) -> None:
    """Feed the fixture draws through the real prompt/parse/pool path and compare CDFs exactly."""
    monkeypatch.setenv("OFFLINE_MODE", "true")
    monkeypatch.setenv("DRY_RUN", "true")
    import run_backtest as rb

    data = json.loads((ROOT / "data" / "backtest_questions.json").read_text(encoding="utf-8"))
    numeric = [q for q in data["questions"] if q["type"] in ("numeric", "discrete")]
    assert len(numeric) == 18
    captured: list[list[float]] = []
    real_score = rb.numeric_cdf_score
    monkeypatch.setattr(rb, "numeric_cdf_score", lambda cdf, *a: captured.append(list(cdf)) or real_score(cdf, *a))
    result = rb.evaluate_dataset(numeric, rb.CalibrationParams())
    bot_col, base_col = rb.STRATEGIES.index("upgraded_bot"), rb.STRATEGIES.index("upgraded_bot_base_cdf")
    for i, q in enumerate(numeric):
        row = captured[i * len(rb.STRATEGIES) : (i + 1) * len(rb.STRATEGIES)]
        monkeypatch.setattr("futureeval_bot.ensemble.compute_horizon_days", lambda *_a, h=q["horizon_days"], **_k: float(h))
        for column, extra in ((bot_col, {}), (base_col, {"base_rate_percentiles": q["base_rate"]["percentiles"]})):
            replies = [{"percentiles": d["percentiles"], **extra} for d in q["model_draws"]]
            live = _forecast(rb.question_from_fixture(q), *replies)
            assert len(live.model_forecasts) == 3
            assert list(live.continuous_cdf) == pytest.approx(row[column], abs=1e-9), q["id"]
    summary = result["summaries"]["all"]
    assert summary["upgraded_bot"]["num_disc_log_score"] == pytest.approx(21.62, abs=0.01)
    assert summary["upgraded_bot_base_cdf"]["num_disc_log_score"] == pytest.approx(25.03, abs=0.01)
