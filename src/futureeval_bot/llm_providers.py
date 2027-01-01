"""Unified multi-provider LLM abstraction with SpendGuard, retries, strict JSON parser, and offline mock."""

from __future__ import annotations

import hashlib
import http.client
import json
import math
import random
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Mapping, Protocol, Sequence

from .config import (
    BotConfig,
    DailyBudgetExceededError,
    SpendCapExceededError,
    assert_metaculus_origin,
)
from .models import STANDARD_PERCENTILES

# Conservative USD per 1M tokens (input, output) estimates used for SpendGuard pre-checks
MODEL_PRICING_USD_PER_1M: dict[str, tuple[float, float]] = {
    "default": (3.0, 15.0),
    "gpt-4.1": (2.0, 8.0),
    "gpt-4.1-mini": (0.4, 1.6),
    "gpt-4.1-nano": (0.1, 0.4),
    "gpt-4o": (2.5, 10.0),
    "gpt-4o-mini": (0.15, 0.6),
    "o3-mini": (1.1, 4.4),
    "o4-mini": (1.1, 4.4),
    "claude-sonnet": (3.0, 15.0),
    "claude-sonnet-4": (3.0, 15.0),
    "claude-opus-4": (15.0, 75.0),
    "claude-haiku": (0.8, 4.0),
    "claude-haiku-4": (0.8, 4.0),
    "gemini-2.5-pro": (1.25, 10.0),
    "gemini-2.5-flash": (0.3, 2.5),
    "gemini-2.5-flash-lite": (0.1, 0.4),
    "deepseek-r1": (0.55, 2.19),
    "deepseek-chat": (0.27, 1.1),
    "mock": (0.0, 0.0),
}

_RELEASE_ON_HTTP_STATUS: frozenset[int] = frozenset({400, 401, 403, 404, 429})


def is_free_model(model: str) -> bool:
    low = model.lower().strip()
    return "mock" in low or low.endswith(":free") or low == "openrouter/free"


def estimate_cost_usd(
    model: str,
    input_tokens: int,
    output_tokens: int,
    *,
    strict_unknown: bool = False,
) -> float:
    low = model.lower()
    if is_free_model(low):
        return 0.0
    matched_rates: tuple[float, float] | None = None
    best_len = -1
    for key, rates in MODEL_PRICING_USD_PER_1M.items():
        if key != "default" and key in low and len(key) > best_len:
            matched_rates = rates
            best_len = len(key)
    if matched_rates is None:
        if strict_unknown:
            raise DailyBudgetExceededError(
                f"Refusing unpriced model {model!r} while a daily budget cap is active"
            )
        in_rate, out_rate = MODEL_PRICING_USD_PER_1M["default"]
    else:
        in_rate, out_rate = matched_rates
    return (max(0, input_tokens) * in_rate + max(0, output_tokens) * out_rate) / 1_000_000.0


def _conservative_input_tokens(prompt: str, *, strict: bool) -> int:
    if strict:
        return max(100, len(prompt.encode("utf-8")))
    return max(100, len(prompt) // 4)


@dataclass(frozen=True)
class SpendReservation:
    reservation_id: str | None
    day: str
    reserved_usd: float


class SpendGuard:
    """Thread-safe per-run and per-UTC-day USD spend cap enforcing hard abort before overspending."""

    def __init__(
        self,
        max_spend_usd: float,
        *,
        max_spend_usd_per_day: float | None = None,
        ledger: Any | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.max_spend_usd = max(0.0, float(max_spend_usd))
        self.max_spend_usd_per_day = (
            max(0.0, float(max_spend_usd_per_day)) if max_spend_usd_per_day is not None else None
        )
        self.ledger = ledger
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self.spent_usd: float = 0.0
        self.total_input_tokens: int = 0
        self.total_output_tokens: int = 0
        self._in_memory_daily_spent: dict[str, float] = {}
        self._in_memory_reservations: dict[str, tuple[str, float]] = {}
        self._in_memory_seq: int = 0
        self._lock = threading.Lock()

    @property
    def has_daily_cap(self) -> bool:
        return self.max_spend_usd_per_day is not None

    def _utc_day(self) -> str:
        dt = self._clock()
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        else:
            dt = dt.astimezone(timezone.utc)
        return dt.strftime("%Y-%m-%d")

    def check_reserve(self, estimated_cost_usd: float, label: str = "llm_call") -> None:
        with self._lock:
            if estimated_cost_usd <= 0.0:
                return
            projected = self.spent_usd + estimated_cost_usd
            if projected > self.max_spend_usd + 1e-12:
                raise SpendCapExceededError(
                    f"SpendGuard blocked {label}: projected ${projected:.4f} > cap ${self.max_spend_usd:.4f}"
                )
            if self.max_spend_usd_per_day is not None:
                day = self._utc_day()
                current_day_spend = (
                    float(self.ledger.daily_spend(day))
                    if self.ledger is not None
                    else self._in_memory_daily_total_locked(day)
                )
                proj_day = current_day_spend + estimated_cost_usd
                if proj_day > self.max_spend_usd_per_day + 1e-12:
                    raise DailyBudgetExceededError(
                        f"SpendGuard daily cap blocked {label} on {day}: "
                        f"projected ${proj_day:.6f} > cap ${self.max_spend_usd_per_day:.6f}"
                    )

    def _in_memory_daily_total_locked(self, day: str) -> float:
        committed = self._in_memory_daily_spent.get(day, 0.0)
        reserved = sum(usd for rday, usd in self._in_memory_reservations.values() if rday == day)
        return committed + reserved

    def reserve(self, estimated_cost_usd: float, label: str = "llm_call") -> SpendReservation | None:
        """Atomically check run & daily caps and persist a daily reservation before a paid call."""
        if estimated_cost_usd <= 0.0:
            return None
        with self._lock:
            projected = self.spent_usd + estimated_cost_usd
            if projected > self.max_spend_usd + 1e-12:
                raise SpendCapExceededError(
                    f"SpendGuard blocked {label}: projected ${projected:.4f} > cap ${self.max_spend_usd:.4f}"
                )
            day = self._utc_day()
            if self.max_spend_usd_per_day is None:
                return SpendReservation(reservation_id=None, day=day, reserved_usd=estimated_cost_usd)
            if self.ledger is not None:
                res_id = self.ledger.reserve_daily_spend(
                    estimated_cost_usd,
                    cap=self.max_spend_usd_per_day,
                    day=day,
                )
                return SpendReservation(reservation_id=res_id, day=day, reserved_usd=estimated_cost_usd)
            proj_day = self._in_memory_daily_total_locked(day) + estimated_cost_usd
            if proj_day > self.max_spend_usd_per_day + 1e-12:
                raise DailyBudgetExceededError(
                    f"SpendGuard daily cap blocked {label} on {day}: "
                    f"projected ${proj_day:.6f} > cap ${self.max_spend_usd_per_day:.6f}"
                )
            self._in_memory_seq += 1
            res_id = f"mem-{self._in_memory_seq}"
            self._in_memory_reservations[res_id] = (day, estimated_cost_usd)
            return SpendReservation(reservation_id=res_id, day=day, reserved_usd=estimated_cost_usd)

    def settle(
        self,
        reservation: SpendReservation | None,
        actual_cost_usd: float,
        input_tokens: int = 0,
        output_tokens: int = 0,
    ) -> None:
        """Settle a completed call against both run totals and the reservation's UTC day."""
        actual = max(0.0, float(actual_cost_usd))
        with self._lock:
            self.spent_usd += actual
            self.total_input_tokens += max(0, int(input_tokens))
            self.total_output_tokens += max(0, int(output_tokens))
            if reservation is None or reservation.reservation_id is None:
                return
            if self.ledger is not None:
                self.ledger.settle_daily_spend(reservation.reservation_id, actual)
            else:
                entry = self._in_memory_reservations.pop(reservation.reservation_id, None)
                day = entry[0] if entry is not None else reservation.day
                self._in_memory_daily_spent[day] = self._in_memory_daily_spent.get(day, 0.0) + actual

    def release(self, reservation: SpendReservation | None) -> None:
        """Release an unbilled reservation after HTTP 400/401/403/404/429."""
        if reservation is None or reservation.reservation_id is None:
            return
        with self._lock:
            if self.ledger is not None:
                self.ledger.release_daily_spend(reservation.reservation_id)
            else:
                self._in_memory_reservations.pop(reservation.reservation_id, None)

    def record(self, cost_usd: float, input_tokens: int = 0, output_tokens: int = 0) -> None:
        with self._lock:
            self.spent_usd += max(0.0, float(cost_usd))
            self.total_input_tokens += max(0, int(input_tokens))
            self.total_output_tokens += max(0, int(output_tokens))


@dataclass(frozen=True)
class LLMResponse:
    text: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    truncated: bool = False  # provider reported the output-token limit was hit


class LLMProvider(Protocol):
    model_name: str

    def complete(self, prompt: str, *, max_tokens: int = 2400, temperature: float = 0.3) -> LLMResponse:
        ...


HttpPostFn = Callable[[str, dict[str, str], bytes, float], tuple[int, str]]


def _default_post(config: BotConfig, url: str, headers: dict[str, str], body: bytes, timeout: float) -> tuple[int, str]:
    config.assert_online_allowed(url)
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", errors="replace")


# Synthetic status for timeouts / dropped connections (inside the retryable 5xx range)
TRANSPORT_ERROR_STATUS: int = 599


def execute_with_retry(
    fn: Callable[[], tuple[int, str]],
    *,
    max_retries: int = 3,
    base_delay_seconds: float = 1.0,
    sleep_fn: Callable[[float], None] = time.sleep,
    rng: random.Random | None = None,
    retry_transport_errors: bool = False,
) -> tuple[int, str]:
    """Retry HTTP 429 / 5xx responses with capped exponential backoff + jitter.

    With `retry_transport_errors`, timeouts and dropped connections are retried too and
    surface as status 599 once exhausted. This is opt-in because a timed-out LLM call may
    still have been billed, which SpendGuard could not see.
    """
    rand = rng or random.Random()
    last_status = 0
    last_body = ""
    for attempt in range(max_retries + 1):
        try:
            status, body = fn()
        except (TimeoutError, ConnectionError, urllib.error.URLError, http.client.HTTPException) as exc:
            if not retry_transport_errors:
                raise
            status, body = TRANSPORT_ERROR_STATUS, f"transport error: {type(exc).__name__}"
        last_status, last_body = status, body
        if status < 400:
            return status, body
        retryable = status == 429 or 500 <= status <= 599
        if status == 429 and "free-models-per-day" in (body or "").lower():
            return status, body
        if not retryable or attempt >= max_retries:
            return status, body
        delay = min(30.0, base_delay_seconds * (2 ** attempt)) * (0.75 + 0.5 * rand.random())
        sleep_fn(delay)
    return last_status, last_body


class OpenAICompatibleProvider:
    """Supports OpenRouter, OpenAI, and optional custom OpenAI-compatible LLM proxies."""

    def __init__(
        self,
        *,
        config: BotConfig,
        base_url: str,
        api_key: str,
        model_name: str,
        spend_guard: SpendGuard,
        extra_headers: Mapping[str, str] | None = None,
        post_fn: HttpPostFn | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model_name = model_name
        self.spend_guard = spend_guard
        self.extra_headers = dict(extra_headers or {})
        self._post = post_fn or (lambda u, h, b, t: _default_post(self.config, u, h, b, t))
        self._sleep = sleep_fn

    def complete(self, prompt: str, *, max_tokens: int = 2400, temperature: float = 0.3) -> LLMResponse:
        url = f"{self.base_url}/chat/completions"
        self.config.assert_online_allowed(url)
        if self.api_key and self.api_key == self.config.metaculus_token:
            assert_metaculus_origin(url)
        strict_daily = self.spend_guard.has_daily_cap
        est_in = _conservative_input_tokens(prompt, strict=strict_daily)
        est_cost = estimate_cost_usd(
            self.model_name, est_in, max_tokens, strict_unknown=strict_daily
        )

        headers = {
            "Content-Type": "application/json",
            "User-Agent": self.config.bot_user_agent,
            **self.extra_headers,
        }
        if self.api_key:  # keyless local proxies are allowed; never substitute another credential
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
        }
        # Reasoning models (e.g., o1/o3/gpt-6) may reject temperature
        if not any(tag in self.model_name.lower() for tag in ("o1-", "o3-", "gpt-6")):
            payload["temperature"] = temperature
        body = json.dumps(payload).encode("utf-8")

        low_model = self.model_name.lower()
        is_free = is_free_model(low_model)
        eff_retries = (
            min(self.config.max_retries, self.config.free_model_max_retries)
            if is_free
            else self.config.max_retries
        )
        last_res: list[SpendReservation | None] = [None]

        def _attempt() -> tuple[int, str]:
            res = self.spend_guard.reserve(est_cost, label=f"openai_compat:{self.model_name}")
            last_res[0] = res
            st, txt = self._post(url, headers, body, self.config.http_timeout_seconds)
            if st in _RELEASE_ON_HTTP_STATUS:
                self.spend_guard.release(res)
                last_res[0] = None
            return st, txt

        status, text = execute_with_retry(
            _attempt,
            max_retries=eff_retries,
            base_delay_seconds=self.config.retry_base_delay_seconds,
            sleep_fn=self._sleep,
        )
        if status >= 400:
            raise RuntimeError(f"LLM HTTP {status} for {self.model_name}: {self.config.redact(text[:300])}")
        data = json.loads(text)
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        truncated = choice.get("finish_reason") == "length"
        content = str(msg.get("content") or "").strip()
        reasoning = str(msg.get("reasoning") or msg.get("reasoning_content") or "").strip()
        if not content and not truncated:
            content = _final_json_from_reasoning(reasoning)
        usage = data.get("usage") or {}
        in_tok = int(usage.get("prompt_tokens") or est_in)
        out_tok = int(usage.get("completion_tokens") or max(1, len(content or reasoning) // 4))
        actual_cost = estimate_cost_usd(self.model_name, in_tok, out_tok)
        self.spend_guard.settle(last_res[0], actual_cost, in_tok, out_tok)
        return LLMResponse(
            text=str(content),
            model=self.model_name,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=actual_cost,
            truncated=truncated,
        )


class AnthropicProvider:
    """Direct Anthropic Messages API provider."""

    def __init__(
        self,
        *,
        config: BotConfig,
        api_key: str,
        model_name: str = "claude-sonnet-4-20250514",
        spend_guard: SpendGuard,
        post_fn: HttpPostFn | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config
        self.api_key = api_key
        self.model_name = model_name
        self.spend_guard = spend_guard
        self._post = post_fn or (lambda u, h, b, t: _default_post(self.config, u, h, b, t))
        self._sleep = sleep_fn

    def complete(self, prompt: str, *, max_tokens: int = 2400, temperature: float = 0.3) -> LLMResponse:
        url = "https://api.anthropic.com/v1/messages"
        self.config.assert_online_allowed(url)
        strict_daily = self.spend_guard.has_daily_cap
        est_in = _conservative_input_tokens(prompt, strict=strict_daily)
        est_cost = estimate_cost_usd(
            self.model_name, est_in, max_tokens, strict_unknown=strict_daily
        )
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
            "User-Agent": self.config.bot_user_agent,
        }
        body = json.dumps(
            {
                "model": self.model_name,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "messages": [{"role": "user", "content": prompt}],
            }
        ).encode("utf-8")
        low_model = self.model_name.lower()
        is_free = is_free_model(low_model)
        eff_retries = (
            min(self.config.max_retries, self.config.free_model_max_retries)
            if is_free
            else self.config.max_retries
        )
        last_res: list[SpendReservation | None] = [None]

        def _attempt() -> tuple[int, str]:
            res = self.spend_guard.reserve(est_cost, label=f"anthropic:{self.model_name}")
            last_res[0] = res
            st, txt = self._post(url, headers, body, self.config.http_timeout_seconds)
            if st in _RELEASE_ON_HTTP_STATUS:
                self.spend_guard.release(res)
                last_res[0] = None
            return st, txt

        status, text = execute_with_retry(
            _attempt,
            max_retries=eff_retries,
            base_delay_seconds=self.config.retry_base_delay_seconds,
            sleep_fn=self._sleep,
        )
        if status >= 400:
            raise RuntimeError(f"Anthropic HTTP {status}: {self.config.redact(text[:300])}")
        data = json.loads(text)
        blocks = data.get("content") or []
        content = "".join(str(b.get("text") or "") for b in blocks if b.get("type") == "text")
        usage = data.get("usage") or {}
        in_tok = int(usage.get("input_tokens") or est_in)
        out_tok = int(usage.get("output_tokens") or max(1, len(content) // 4))
        cost = estimate_cost_usd(self.model_name, in_tok, out_tok)
        self.spend_guard.settle(last_res[0], cost, in_tok, out_tok)
        return LLMResponse(
            text=content,
            model=self.model_name,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=cost,
            truncated=data.get("stop_reason") == "max_tokens",
        )


class GeminiProvider:
    """Direct Google Gemini generateContent API provider."""

    def __init__(
        self,
        *,
        config: BotConfig,
        api_key: str,
        model_name: str = "gemini-2.5-pro",
        spend_guard: SpendGuard,
        post_fn: HttpPostFn | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config
        self.api_key = api_key
        self.model_name = model_name
        self.spend_guard = spend_guard
        self._post = post_fn or (lambda u, h, b, t: _default_post(self.config, u, h, b, t))
        self._sleep = sleep_fn

    def complete(self, prompt: str, *, max_tokens: int = 2400, temperature: float = 0.3) -> LLMResponse:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model_name}:generateContent"
        self.config.assert_online_allowed(url)
        strict_daily = self.spend_guard.has_daily_cap
        est_in = _conservative_input_tokens(prompt, strict=strict_daily)
        est_cost = estimate_cost_usd(
            self.model_name, est_in, max_tokens, strict_unknown=strict_daily
        )
        headers = {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
            "User-Agent": self.config.bot_user_agent,
        }
        body = json.dumps(
            {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens},
            }
        ).encode("utf-8")
        low_model = self.model_name.lower()
        is_free = is_free_model(low_model)
        eff_retries = (
            min(self.config.max_retries, self.config.free_model_max_retries)
            if is_free
            else self.config.max_retries
        )
        last_res: list[SpendReservation | None] = [None]

        def _attempt() -> tuple[int, str]:
            res = self.spend_guard.reserve(est_cost, label=f"gemini:{self.model_name}")
            last_res[0] = res
            st, txt = self._post(url, headers, body, self.config.http_timeout_seconds)
            if st in _RELEASE_ON_HTTP_STATUS:
                self.spend_guard.release(res)
                last_res[0] = None
            return st, txt

        status, text = execute_with_retry(
            _attempt,
            max_retries=eff_retries,
            base_delay_seconds=self.config.retry_base_delay_seconds,
            sleep_fn=self._sleep,
        )
        if status >= 400:
            raise RuntimeError(f"Gemini HTTP {status}: {self.config.redact(text[:300])}")
        data = json.loads(text)
        cands = data.get("candidates") or [{}]
        parts = ((cands[0].get("content") or {}).get("parts")) or []
        content = "".join(str(p.get("text") or "") for p in parts)
        usage = data.get("usageMetadata") or {}
        in_tok = int(usage.get("promptTokenCount") or est_in)
        cand_tok = int(usage.get("candidatesTokenCount") or max(1, len(content) // 4))
        thought_tok = int(usage.get("thoughtsTokenCount") or 0)
        out_tok = cand_tok + max(0, thought_tok)
        cost = estimate_cost_usd(self.model_name, in_tok, out_tok)
        self.spend_guard.settle(last_res[0], cost, in_tok, out_tok)
        return LLMResponse(
            text=content,
            model=self.model_name,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=cost,
            truncated=cands[0].get("finishReason") == "MAX_TOKENS",
        )


class MockLLMProvider:
    """Deterministic zero-cost offline stub generating structured JSON forecasts."""

    def __init__(self, model_name: str = "mock-calibrated-v1", bias_logit: float = 0.0) -> None:
        self.model_name = model_name
        self.bias_logit = bias_logit

    def complete(self, prompt: str, *, max_tokens: int = 2400, temperature: float = 0.3) -> LLMResponse:
        digest = hashlib.sha256(f"{self.model_name}:{prompt[:400]}".encode("utf-8")).digest()
        u = int.from_bytes(digest[:4], "big") / float(2**32)

        # Detect prompt question type cleanly
        if '"percentiles"' in prompt:
            lo_match = re.search(r"Lower bound\s+(-?\d+(?:\.\d+)?)", prompt)
            hi_match = re.search(r"Upper bound\s+(-?\d+(?:\.\d+)?)", prompt)
            zp_match = re.search(r"zero_point=(-?\d+(?:\.\d+)?)", prompt)
            lo = float(lo_match.group(1)) if lo_match else 0.0
            hi = float(hi_match.group(1)) if hi_match else 100.0
            zp = float(zp_match.group(1)) if zp_match else None
            # Build smooth well-behaved percentile dict in CDF-location space
            center = 0.35 + 0.30 * u
            spread = 0.14 + 0.05 * ((digest[4] % 10) / 10.0)
            z_scores = {
                1: -2.33, 5: -1.64, 10: -1.28, 20: -0.84, 40: -0.25,
                50: 0.0, 60: 0.25, 80: 0.84, 90: 1.28, 95: 1.64, 99: 2.33,
            }
            span = hi - lo

            def _mock_percentiles(mid: float, width: float) -> dict[str, float]:
                pct_map: dict[str, float] = {}
                for p in STANDARD_PERCENTILES:
                    loc = min(0.98, max(0.02, mid + width * z_scores[p] / 1.5))
                    if zp is not None and lo > zp:
                        ratio = (hi - zp) / (lo - zp)
                        val = lo + span * (math.pow(ratio, loc) - 1.0) / (ratio - 1.0)
                    else:
                        val = lo + span * loc
                    pct_map[str(p)] = round(val, 4)
                # Enforce strict non-decreasing after rounding
                prev = None
                for p in STANDARD_PERCENTILES:
                    k = str(p)
                    if prev is not None and pct_map[k] <= prev:
                        pct_map[k] = round(prev + max(1e-4, span * 0.002), 4)
                    prev = pct_map[k]
                return pct_map

            payload = {
                "percentiles": _mock_percentiles(center, spread),
                "base_rate_percentiles": _mock_percentiles(0.5, spread * 1.3),
                "confidence": round(0.5 + 0.2 * u, 2),
                "key_factors": ["Mock base rate trend", "Mock historical dispersion"],
                "reasoning_summary": f"Offline deterministic mock numeric forecast from {self.model_name}.",
            }
        elif '"option_probabilities"' in prompt:
            opt_match = re.search(r"Exact options \(must match verbatim\): (\[.*?\])", prompt)
            options: list[str] = []
            if opt_match:
                try:
                    raw_opts = opt_match.group(1).replace("'", '"')
                    options = [str(o) for o in json.loads(raw_opts)]
                except json.JSONDecodeError:
                    options = []
            if not options:
                options = ["Option A", "Option B"]
            weights = [
                max(0.05, 0.2 + ((digest[(i + 2) % len(digest)] / 255.0) * 0.8))
                for i in range(len(options))
            ]
            s = sum(weights)
            probs = {opt: round(w / s, 4) for opt, w in zip(options, weights)}
            base_probs = {opt: round(1.0 / len(options), 4) for opt in options}
            payload = {
                "base_rate_options": base_probs,
                "option_probabilities": probs,
                "confidence": 0.55,
                "key_factors": ["Mock status quo weighting", "Mock historical distribution"],
                "reasoning_summary": f"Offline deterministic mock MC forecast from {self.model_name}.",
            }
        else:
            raw_z = (u - 0.5) * 2.2 + self.bias_logit
            p = round(1.0 / (1.0 + math.exp(-raw_z)), 3)
            br = round(1.0 / (1.0 + math.exp(-(raw_z * 0.5))), 3)
            payload = {
                "base_rate": br,
                "probability": p,
                "confidence": round(0.45 + 0.35 * u, 2),
                "key_factors": ["Mock base rate", "Mock retrieved evidence"],
                "reasoning_summary": f"Offline deterministic mock binary forecast from {self.model_name}.",
            }

        return LLMResponse(
            text=f"Reasoning complete.\n```json\n{json.dumps(payload, indent=2)}\n```",
            model=self.model_name,
            input_tokens=0,
            output_tokens=0,
            cost_usd=0.0,
        )


def build_provider_panel(config: BotConfig, spend_guard: SpendGuard) -> list[LLMProvider]:
    """Construct diverse 1-3 model panel from configured credentials (graceful degradation)."""
    if config.offline_mode:
        return [
            MockLLMProvider("mock-anchor-v1", bias_logit=-0.15),
            MockLLMProvider("mock-bayesian-v1", bias_logit=0.05),
            MockLLMProvider("mock-contrarian-v1", bias_logit=0.20),
        ]

    # Explicit user model list (`provider:model`)
    providers: list[LLMProvider] = []
    if config.ensemble_models:
        for spec in config.ensemble_models:
            if ":" not in spec:
                continue
            prov, model = spec.split(":", 1)
            prov = prov.strip().lower()
            model = model.strip()
            if prov == "openrouter" and config.openrouter_api_key:
                providers.append(
                    OpenAICompatibleProvider(
                        config=config,
                        base_url="https://openrouter.ai/api/v1",
                        api_key=config.openrouter_api_key,
                        model_name=model,
                        spend_guard=spend_guard,
                        extra_headers={"HTTP-Referer": "https://github.com/XYZyrAI/metaculus-futureeval-bot"},
                    )
                )
            elif prov == "openai" and config.openai_api_key:
                providers.append(
                    OpenAICompatibleProvider(
                        config=config,
                        base_url="https://api.openai.com/v1",
                        api_key=config.openai_api_key,
                        model_name=model,
                        spend_guard=spend_guard,
                    )
                )
            elif prov == "proxy" and config.llm_proxy_base_url:
                providers.append(
                    OpenAICompatibleProvider(
                        config=config,
                        base_url=config.llm_proxy_base_url,
                        api_key=config.llm_proxy_api_key,
                        model_name=model,
                        spend_guard=spend_guard,
                    )
                )
            elif prov == "anthropic" and config.anthropic_api_key:
                providers.append(
                    AnthropicProvider(
                        config=config,
                        api_key=config.anthropic_api_key,
                        model_name=model,
                        spend_guard=spend_guard,
                    )
                )
            elif prov == "gemini" and config.gemini_api_key:
                providers.append(
                    GeminiProvider(
                        config=config,
                        api_key=config.gemini_api_key,
                        model_name=model,
                        spend_guard=spend_guard,
                    )
                )
        if providers:
            return providers

    # Auto-detect best available panel
    if config.openrouter_api_key:
        for model in (
            "anthropic/claude-sonnet-4",
            "openai/gpt-4.1",
            "google/gemini-2.5-pro",
        ):
            providers.append(
                OpenAICompatibleProvider(
                    config=config,
                    base_url="https://openrouter.ai/api/v1",
                    api_key=config.openrouter_api_key,
                    model_name=model,
                    spend_guard=spend_guard,
                    extra_headers={"HTTP-Referer": "https://github.com/XYZyrAI/metaculus-futureeval-bot"},
                )
            )
        return providers

    if config.anthropic_api_key:
        providers.append(AnthropicProvider(config=config, api_key=config.anthropic_api_key, spend_guard=spend_guard))
    if config.openai_api_key:
        providers.append(
            OpenAICompatibleProvider(
                config=config,
                base_url="https://api.openai.com/v1",
                api_key=config.openai_api_key,
                model_name="gpt-4.1",
                spend_guard=spend_guard,
            )
        )
    if config.gemini_api_key:
        providers.append(GeminiProvider(config=config, api_key=config.gemini_api_key, spend_guard=spend_guard))
    if not providers and config.llm_proxy_base_url:
        providers.append(
            OpenAICompatibleProvider(
                config=config,
                base_url=config.llm_proxy_base_url,
                api_key=config.llm_proxy_api_key,
                model_name="gpt-4.1",
                spend_guard=spend_guard,
            )
        )
    return providers


# ---- Strict structured JSON parsing ----
#
# Rule for every parser below: the forecast is the LAST JSON object that carries the
# required key. If that object is cut off, only fields that were completely written are
# used. Anything else raises `ValueError`, so the slot is dropped. Never guess from prose.

_JSON_DECODER = json.JSONDecoder()
_JSON_OBJECT_START = re.compile(r'\{\s*(?:"|\Z)')
# What may legally follow a complete value. A number ending at EOF may itself be cut short.
_VALUE_END = re.compile(r'\s*[,}\]]|\s+(?:"|`|\Z)')


def _scan_broken_object(text: str, start: int) -> tuple[int | None, dict[str, int]]:
    """Scan a `{...}` that failed to decode.

    Returns `(end, {top_level_key: value_offset})`; `end` is None when it never closes.
    """
    keys: dict[str, int] = {}
    depth = 0
    i = start
    while i < len(text):
        ch = text[i]
        if ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
            if depth == 0:
                return i + 1, keys
        elif ch == '"':
            j = i + 1
            while j < len(text) and text[j] != '"':
                j += 2 if text[j] == "\\" else 1
            if j >= len(text):
                return None, keys
            colon = re.compile(r"\s*:\s*").match(text, j + 1)
            if depth == 1 and colon:
                keys[text[i + 1 : j]] = colon.end()
                i = colon.end()
                continue
            i = j
        i += 1
    return None, keys


def _recover_complete_fields(text: str, keys: Mapping[str, int]) -> dict[str, Any]:
    """Keep only the fields of a broken object whose values were written out in full."""
    out: dict[str, Any] = {}
    for key, pos in keys.items():
        try:
            value, end = _JSON_DECODER.raw_decode(text, pos)
        except (ValueError, RecursionError):
            continue
        if isinstance(value, (dict, list)) or _VALUE_END.match(text, end):
            out[key] = value
    return out


def _last_json_answer(text: str, required_key: str | None) -> tuple[dict[str, Any], bool] | None:
    """Return `(fields, was_broken)` for the last JSON object, or None if there is none.

    Objects nested in a broken one are not candidates: they are scenarios or base rates,
    not the answer. An unterminated object always wins over earlier drafts, even when its
    required key is missing, because it is where the final answer was being written.
    """
    found: tuple[dict[str, Any], bool] | None = None
    i = 0
    while (i := text.find("{", i)) != -1:
        try:
            obj, end = _JSON_DECODER.raw_decode(text, i)
        except (ValueError, RecursionError):
            if not _JSON_OBJECT_START.match(text, i):
                i += 1
                continue
            broken_end, keys = _scan_broken_object(text, i)
            if broken_end is None:
                return _recover_complete_fields(text, keys), True
            if required_key is None or required_key in keys:
                found = (_recover_complete_fields(text, keys), True)
            i = broken_end
            continue
        if required_key is None or required_key in obj:
            found = (obj, False)
        i = end
    return found


def extract_json_object(text: str, required_key: str | None = None) -> dict[str, Any] | None:
    """Return the last COMPLETE JSON object (fenced or not) that carries `required_key`.

    Returns None when a later object was started but is broken or cut off.
    """
    answer = _last_json_answer(text or "", required_key)
    return None if answer is None or answer[1] else answer[0]


def _final_json_from_reasoning(reasoning: str) -> str:
    """Salvage a forecast from a reasoning trace only if it ENDS with a complete forecast object."""
    body = re.sub(r"\s*```\s*\Z", "", reasoning).rstrip()
    i = 0
    while (i := body.find("{", i)) != -1:
        try:
            obj, end = _JSON_DECODER.raw_decode(body, i)
        except (ValueError, RecursionError):
            i += 1
            continue
        if end == len(body) and {"probability", "percentiles", "option_probabilities"} & obj.keys():
            return body[i:]
        i = end
    return ""


def _to_number(val: Any) -> tuple[float, bool] | None:
    """Parse a JSON number or numeric string into `(value, has_percent_sign)`; None if invalid."""
    if isinstance(val, bool) or not isinstance(val, (int, float, str)):
        return None
    s = str(val).strip()
    m = re.fullmatch(r"([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*(%?)", s)
    if not m:
        return None
    f = float(m.group(1))
    return (f, bool(m.group(2))) if math.isfinite(f) else None


def strict_probability(val: Any) -> float | None:
    """Parse one probability written as 0-1, as a bare percent (2-100), or with a `%` sign.

    Booleans, NaN/inf and out-of-range values give None. So do a bare integer `1` (1% or
    100%?) and bare values strictly between 1 and 2, which are ambiguous.
    """
    parsed = _to_number(val)
    if parsed is None:
        return None
    f, is_pct = parsed
    if not 0.0 <= f <= 100.0:
        return None
    if is_pct:
        return f / 100.0
    if str(val).strip() == "1" or 1.0 < f < 2.0:
        return None
    return f / 100.0 if f > 1.0 else f


def _is_bare_fraction(val: Any) -> bool:
    parsed = _to_number(val)
    return parsed is not None and not parsed[1] and 0.0 < parsed[0] <= 1.0


def _is_bare_percent(val: Any) -> bool:
    parsed = _to_number(val)
    return parsed is not None and not parsed[1] and parsed[0] > 1.0


def parse_binary_response(text: str) -> tuple[float, float | None, float, str, tuple[str, ...]]:
    """Return `(probability, base_rate, confidence, summary, warnings)` or raise `ValueError`."""
    warnings: list[str] = []
    answer = _last_json_answer(text or "", "probability")
    if answer is None or "probability" not in answer[0]:
        raise ValueError("No complete JSON `probability` field in LLM response")
    obj, was_broken = answer
    if was_broken:
        warnings.append("recovered_from_broken_json")
    raw_p, raw_br = obj["probability"], obj.get("base_rate")
    p = strict_probability(raw_p)
    if p is None:
        raise ValueError("JSON `probability` is not a valid, unambiguous probability")
    if _is_bare_fraction(raw_p) and _is_bare_percent(raw_br):
        raise ValueError("`probability` and `base_rate` use different scales; refusing to guess")
    br = strict_probability(raw_br)
    if _is_bare_percent(raw_p) and _is_bare_fraction(raw_br):
        br = None
    if raw_br is not None and br is None:
        warnings.append("ignored_invalid_base_rate")
    conf = strict_probability(obj.get("confidence")) or 0.5
    summary = str(obj.get("reasoning_summary") or obj.get("summary") or "").strip()
    return p, br, conf, summary, tuple(warnings)


# ---- Numeric percentiles ----

_MAGNITUDES: dict[str, float] = {
    "k": 1e3, "thousand": 1e3, "thousands": 1e3,
    "m": 1e6, "mn": 1e6, "million": 1e6, "millions": 1e6,
    "b": 1e9, "bn": 1e9, "billion": 1e9, "billions": 1e9,
    "t": 1e12, "tn": 1e12, "trillion": 1e12, "trillions": 1e12,
}
_NUMBER_WITH_UNIT = re.compile(
    r"[~≈<>≤≥]?\s*(?P<sign>[-+]?)\s*(?P<cur>(?:USD?|EUR|GBP)?\s*[$€£¥]?)\s*(?P<sign2>[-+]?)"
    r"(?P<num>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?|\.\d+)\s*(?P<rest>.*)",
    re.DOTALL,
)


def _parse_quantity(val: Any, unit: str = "") -> tuple[float, float] | None:
    """Parse `"$1.2 million"`, `"5e6"`, `"4 members"`... into `(number, magnitude)`.

    `magnitude` is already relative to the question's unit: for a question asked in
    "million USD", "1.2 million" is `(1.2, 1.0)`. Dates and ranges give None.
    """
    if isinstance(val, bool) or not isinstance(val, (int, float, str)):
        return None
    m = _NUMBER_WITH_UNIT.fullmatch(str(val).strip())
    if not m or (m["sign"] and m["sign2"]):
        return None
    rest = m["rest"].strip()
    if re.search(r"(?<![A-Za-z^])\d", rest):  # "2027-03-01", "4-5", "5 to 7"
        return None
    number = float(m["num"].replace(",", ""))
    if "-" in (m["sign"], m["sign2"]):
        number = -number
    magnitude = 1.0
    word_m = re.match(r"[A-Za-z]+", rest)
    word = word_m.group(0) if word_m else ""
    unit_clean = unit.strip().lower()
    if word.lower() in _MAGNITUDES and unit_clean not in (word.lower(), rest.lower()):
        if word in ("m", "b", "t") and not m["cur"].strip():
            return None  # metres / bytes / tonnes, or millions / billions / trillions?
        unit_scale = next(
            (_MAGNITUDES[t.lower()] for t in re.findall(r"[A-Za-z]+", unit)
             if t.lower() in _MAGNITUDES and (len(t) > 1 or t.isupper())),
            1.0,
        )
        magnitude = _MAGNITUDES[word.lower()] / unit_scale
    return (number, magnitude) if math.isfinite(number * magnitude) else None


def _resolve_quantities(
    quantities: Mapping[float, tuple[float, float]],
    bounds: tuple[float, float] | None,
    warnings: list[str],
) -> dict[float, float]:
    scaled = {k: n * mag for k, (n, mag) in quantities.items()}
    if bounds is not None and any(mag != 1.0 for _, mag in quantities.values()):
        lo, hi = bounds
        raw = {k: n for k, (n, _) in quantities.items()}
        # "1.2 million" on a 0-10 question whose unit field is blank: it is asked in millions
        if not any(lo <= v <= hi for v in scaled.values()) and all(lo <= v <= hi for v in raw.values()):
            warnings.append("magnitude_word_is_question_unit")
            return raw
    return scaled


def _parse_percentile_map(
    raw: Any, unit: str, bounds: tuple[float, float] | None, warnings: list[str]
) -> dict[float, float]:
    quantities: dict[float, tuple[float, float]] = {}
    for k, v in (raw.items() if isinstance(raw, dict) else ()):
        k_clean = str(k).strip().lstrip("pP").rstrip("%")
        if not re.fullmatch(r"\d{1,2}(?:\.\d+)?", k_clean) or float(k_clean) <= 0.0:
            continue
        q = _parse_quantity(v, unit)
        if q is None:
            warnings.append(f"unreadable_percentile_{k_clean}")
        else:
            quantities[float(k_clean)] = q
    return _resolve_quantities(quantities, bounds, warnings)


def parse_numeric_response(
    text: str,
    *,
    unit: str = "",
    bounds: tuple[float, float] | None = None,
    truncated: bool = False,
) -> tuple[dict[float, float], float, str, tuple[str, ...]]:
    """Return `(percentiles_dict, confidence, summary, warnings)` or raise `ValueError`."""
    text = text or ""
    warnings: list[str] = []
    answer = _last_json_answer(text, "percentiles")
    if answer is None:  # some models put the percentile keys at the top level
        answer = _last_json_answer(text, None)
        raw_map: Any = answer[0] if answer and not answer[1] else None
    else:
        raw_map = answer[0].get("percentiles")
    if answer is not None:
        if answer[1]:
            warnings.append("recovered_from_broken_json")
        parsed = _parse_percentile_map(raw_map, unit, bounds, warnings)
        if len(parsed) >= 2:
            conf = strict_probability(answer[0].get("confidence")) or 0.5
            summary = str(answer[0].get("reasoning_summary") or "").strip()
            return parsed, conf, summary, tuple(warnings)
        raise ValueError("JSON response has fewer than 2 valid percentiles")

    # Line fallback (`P50: -12.3`, `10th percentile: $62.5`, `- **50%**: 71.4`) for complete
    # replies without any JSON. In a cut-off reply such lines may be the base rate instead.
    quantities: dict[float, tuple[float, float]] = {}
    for line in [] if truncated else text.splitlines():
        m = re.search(
            r"(?i)(?:percentile\s*|\bp|\*\*|\b)(\d{1,2}(?:\.\d+)?)\s*(?:st|nd|rd|th)?\s*(?:percentile|%)?\**\s*[:=]\s*(\S.*)",
            line,
        )
        if m:
            label_chunk = line[: m.start(2)].lower()
            if not any(tok in label_chunk for tok in ("percentile", "%", "p" + m.group(1).split(".")[0])):
                continue
            q = _parse_quantity(m.group(2).strip().strip("*"), unit)
            if float(m.group(1)) > 0.0 and q is not None:
                quantities[float(m.group(1))] = q
    if len(quantities) >= 2:
        warnings.append("used_regex_percentile_fallback")
        return _resolve_quantities(quantities, bounds, warnings), 0.45, text[-400:].strip(), tuple(warnings)

    raise ValueError("Could not parse >=2 numeric percentiles from LLM response")


def parse_base_rate_percentiles(
    text: str,
    *,
    unit: str = "",
    bounds: tuple[float, float] | None = None,
) -> dict[float, float] | None:
    """Return the optional outside-view `base_rate_percentiles` from the same answer object."""
    answer = _last_json_answer(text or "", "percentiles")
    if answer is None:
        return None
    parsed = _parse_percentile_map(answer[0].get("base_rate_percentiles"), unit, bounds, [])
    return parsed if len(parsed) >= 3 else None


# ---- Multiple choice ----

def scale_option_vector(values: Sequence[Any]) -> list[float]:
    """Convert raw option values to 0-1 using ONE scale for the whole vector, or raise `ValueError`.

    Percent scale applies if any value exceeds 1 or carries a `%` sign; then every entry is
    divided by 100. The vector must also add up on the chosen scale.
    """
    parsed = [_to_number(v) for v in values]
    if any(x is None or not 0.0 <= x[0] <= 100.0 for x in parsed):
        raise ValueError("Option probabilities must be finite numbers between 0 and 100")
    entries = [x for x in parsed if x is not None]
    nums = [f for f, _ in entries]
    total = sum(nums)
    signed = [is_pct for _, is_pct in entries]
    if any(signed) and any(not is_pct and 0.0 < f < 1.0 for f, is_pct in entries):
        raise ValueError("Option probabilities mix `%` values and fractions")
    if any(signed) or max(nums, default=0.0) > 1.0 or total > 1.5:
        if not 90.0 <= total <= 105.0:
            raise ValueError(f"Percent-scale option probabilities sum to {total:g}, expected about 100")
        return [f / 100.0 for f in nums]
    if total < 0.9:
        raise ValueError(f"Option probabilities sum to {total:g}, expected about 1")
    return nums


def _match_option_values(raw_map: Mapping[str, Any], options: Sequence[str]) -> list[Any] | None:
    """Match each option to its own raw entry (exact, normalized, then unique substring)."""
    def norm(s: Any) -> str:
        return re.sub(r"[^a-z0-9]+", " ", str(s).strip().lower()).strip()

    entries = [(k, norm(k)) for k in raw_map]
    matched: list[str] = []
    for opt in options:
        opt_n = norm(opt)
        candidates = [k for k, _ in entries if k == opt]
        if not candidates:
            candidates = [k for k, kn in entries if kn == opt_n]
        if not candidates and opt_n:
            candidates = [k for k, kn in entries if kn and (opt_n in kn or kn in opt_n)]
        if len(candidates) != 1:
            return None
        matched.append(candidates[0])
    if len(set(matched)) != len(matched):
        return None  # one reply entry cannot supply two options
    return [raw_map[k] for k in matched]


def parse_multiple_choice_response(
    text: str,
    options: Sequence[str],
) -> tuple[dict[str, float], dict[str, float] | None, float, str, tuple[str, ...]]:
    """Return `(option_probs, base_rate_options, confidence, summary, warnings)` or raise `ValueError`."""
    warnings: list[str] = []
    answer = _last_json_answer(text or "", "option_probabilities")
    raw_map = answer[0].get("option_probabilities") if answer else None
    if answer is None or not isinstance(raw_map, dict):
        raise ValueError("No complete JSON `option_probabilities` object in LLM response")
    obj, was_broken = answer
    if was_broken:
        warnings.append("recovered_from_broken_json")
    values = _match_option_values(raw_map, options)
    if values is None:
        raise ValueError("Could not match a probability to every multiple-choice option")
    probs = dict(zip(options, scale_option_vector(values)))

    br_map: dict[str, float] | None = None
    raw_br = obj.get("base_rate_options")
    if raw_br is not None:
        try:
            br_values = _match_option_values(raw_br, options) if isinstance(raw_br, dict) else None
            if br_values is None:
                raise ValueError("incomplete base_rate_options")
            br_map = dict(zip(options, scale_option_vector(br_values)))
        except ValueError:
            warnings.append("ignored_invalid_base_rate_options")
    conf = strict_probability(obj.get("confidence")) or 0.5
    summary = str(obj.get("reasoning_summary") or "").strip()
    return probs, br_map, conf, summary, tuple(warnings)
