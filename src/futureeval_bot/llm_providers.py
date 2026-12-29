"""Unified multi-provider LLM abstraction with SpendGuard, retries, strict JSON parser, and offline mock."""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Protocol, Sequence

from .config import BotConfig, SpendCapExceededError
from .models import STANDARD_PERCENTILES

# Conservative USD per 1M tokens (input, output) estimates used for SpendGuard pre-checks
MODEL_PRICING_USD_PER_1M: dict[str, tuple[float, float]] = {
    "default": (3.0, 15.0),
    "gpt-4.1": (2.0, 8.0),
    "gpt-4.1-mini": (0.4, 1.6),
    "gpt-4o": (2.5, 10.0),
    "gpt-4o-mini": (0.15, 0.6),
    "claude-sonnet": (3.0, 15.0),
    "claude-haiku": (0.8, 4.0),
    "gemini-2.5-pro": (1.25, 10.0),
    "gemini-2.5-flash": (0.3, 2.5),
    "mock": (0.0, 0.0),
}


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    low = model.lower()
    if "mock" in low or low.endswith(":free") or low == "openrouter/free":
        return 0.0
    in_rate, out_rate = MODEL_PRICING_USD_PER_1M["default"]
    for key, rates in MODEL_PRICING_USD_PER_1M.items():
        if key != "default" and key in low:
            in_rate, out_rate = rates
            break
    return (max(0, input_tokens) * in_rate + max(0, output_tokens) * out_rate) / 1_000_000.0


class SpendGuard:
    """Thread-safe per-run USD spend cap enforcing hard abort before overspending."""

    def __init__(self, max_spend_usd: float) -> None:
        self.max_spend_usd = max(0.0, float(max_spend_usd))
        self.spent_usd: float = 0.0
        self.total_input_tokens: int = 0
        self.total_output_tokens: int = 0
        self._lock = threading.Lock()

    def check_reserve(self, estimated_cost_usd: float, label: str = "llm_call") -> None:
        with self._lock:
            if estimated_cost_usd <= 0.0:
                return
            projected = self.spent_usd + estimated_cost_usd
            if projected > self.max_spend_usd + 1e-12:
                raise SpendCapExceededError(
                    f"SpendGuard blocked {label}: projected ${projected:.4f} > cap ${self.max_spend_usd:.4f}"
                )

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


def execute_with_retry(
    fn: Callable[[], tuple[int, str]],
    *,
    max_retries: int = 3,
    base_delay_seconds: float = 1.0,
    sleep_fn: Callable[[float], None] = time.sleep,
    rng: random.Random | None = None,
) -> tuple[int, str]:
    """Retry HTTP 429 / 5xx responses with capped exponential backoff + jitter."""
    rand = rng or random.Random()
    last_status = 0
    last_body = ""
    for attempt in range(max_retries + 1):
        status, body = fn()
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
        est_in = max(100, len(prompt) // 4)
        est_cost = estimate_cost_usd(self.model_name, est_in, max_tokens)
        self.spend_guard.check_reserve(est_cost, label=f"openai_compat:{self.model_name}")

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "User-Agent": self.config.bot_user_agent,
            **self.extra_headers,
        }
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
        is_free = low_model.endswith(":free") or low_model == "openrouter/free"
        eff_retries = (
            min(self.config.max_retries, self.config.free_model_max_retries)
            if is_free
            else self.config.max_retries
        )
        status, text = execute_with_retry(
            lambda: self._post(url, headers, body, self.config.http_timeout_seconds),
            max_retries=eff_retries,
            base_delay_seconds=self.config.retry_base_delay_seconds,
            sleep_fn=self._sleep,
        )
        if status >= 400:
            raise RuntimeError(f"LLM HTTP {status} for {self.model_name}: {self.config.redact(text[:300])}")
        data = json.loads(text)
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        content = str(msg.get("content") or "").strip()
        if not content:
            content = str(msg.get("reasoning") or msg.get("reasoning_content") or "").strip()
        usage = data.get("usage") or {}
        in_tok = int(usage.get("prompt_tokens") or est_in)
        out_tok = int(usage.get("completion_tokens") or max(1, len(content) // 4))
        actual_cost = estimate_cost_usd(self.model_name, in_tok, out_tok)
        self.spend_guard.record(actual_cost, in_tok, out_tok)
        return LLMResponse(
            text=str(content),
            model=self.model_name,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=actual_cost,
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
        est_in = max(100, len(prompt) // 4)
        self.spend_guard.check_reserve(
            estimate_cost_usd(self.model_name, est_in, max_tokens),
            label=f"anthropic:{self.model_name}",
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
        is_free = low_model.endswith(":free") or low_model == "openrouter/free"
        eff_retries = (
            min(self.config.max_retries, self.config.free_model_max_retries)
            if is_free
            else self.config.max_retries
        )
        status, text = execute_with_retry(
            lambda: self._post(url, headers, body, self.config.http_timeout_seconds),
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
        self.spend_guard.record(cost, in_tok, out_tok)
        return LLMResponse(text=content, model=self.model_name, input_tokens=in_tok, output_tokens=out_tok, cost_usd=cost)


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
        est_in = max(100, len(prompt) // 4)
        self.spend_guard.check_reserve(
            estimate_cost_usd(self.model_name, est_in, max_tokens),
            label=f"gemini:{self.model_name}",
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
        is_free = low_model.endswith(":free") or low_model == "openrouter/free"
        eff_retries = (
            min(self.config.max_retries, self.config.free_model_max_retries)
            if is_free
            else self.config.max_retries
        )
        status, text = execute_with_retry(
            lambda: self._post(url, headers, body, self.config.http_timeout_seconds),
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
        out_tok = int(usage.get("candidatesTokenCount") or max(1, len(content) // 4))
        cost = estimate_cost_usd(self.model_name, in_tok, out_tok)
        self.spend_guard.record(cost, in_tok, out_tok)
        return LLMResponse(text=content, model=self.model_name, input_tokens=in_tok, output_tokens=out_tok, cost_usd=cost)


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
            pct_map: dict[str, float] = {}
            span = hi - lo
            for p in STANDARD_PERCENTILES:
                loc = min(0.98, max(0.02, center + spread * z_scores[p] / 1.5))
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
            payload = {
                "percentiles": pct_map,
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
                        api_key=config.llm_proxy_api_key or config.metaculus_token,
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
                api_key=config.llm_proxy_api_key or config.metaculus_token,
                model_name="gpt-4.1",
                spend_guard=spend_guard,
            )
        )
    return providers


# ---- Robust structured JSON / fallback parsing ----

def extract_json_object(text: str) -> dict[str, Any] | None:
    """Extract the last valid JSON object from fenced code blocks or raw text."""
    if not text:
        return None
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    for block in reversed(fenced):
        try:
            obj = json.loads(block)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue

    # Balanced-brace scan from end for unfenced JSON objects
    candidates: list[str] = []
    depth = 0
    start = -1
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start >= 0:
                candidates.append(text[start : i + 1])
                start = -1
    for cand in reversed(candidates):
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None


def _coerce_probability(val: Any) -> float | None:
    if val is None:
        return None
    if isinstance(val, str):
        s = val.strip().rstrip("%")
        try:
            f = float(s)
        except ValueError:
            return None
        if val.strip().endswith("%") or f > 1.0:
            f /= 100.0
    elif isinstance(val, (int, float)):
        f = float(val)
        if f > 1.0 and f <= 100.0:
            f /= 100.0
    else:
        return None
    if math.isnan(f) or math.isinf(f):
        return None
    return f


def parse_binary_response(text: str) -> tuple[float, float | None, float, str, tuple[str, ...]]:
    """Return `(probability, base_rate, confidence, summary, warnings)` or raise `ValueError`."""
    warnings: list[str] = []
    obj = extract_json_object(text)
    if obj is not None:
        p = _coerce_probability(obj.get("probability"))
        br = _coerce_probability(obj.get("base_rate"))
        conf = _coerce_probability(obj.get("confidence")) or 0.5
        summary = str(obj.get("reasoning_summary") or obj.get("summary") or "").strip()
        if p is not None:
            return p, br, conf, summary, tuple(warnings)
        warnings.append("json_missing_valid_probability")

    # Fallback regex extraction (e.g., `Probability: 64%` or `0.64`)
    matches = re.findall(r"(?i)probability\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)\s*(%?)", text)
    if matches:
        num_str, pct_flag = matches[-1]
        val = float(num_str)
        if pct_flag or val > 1.0:
            val /= 100.0
        warnings.append("used_regex_fallback")
        return val, None, 0.5, text[-400:].strip(), tuple(warnings)

    pct_matches = re.findall(r"([0-9]+(?:\.[0-9]+)?)\s*%", text)
    if pct_matches:
        val = float(pct_matches[-1]) / 100.0
        warnings.append("used_percent_tail_fallback")
        return val, None, 0.4, text[-400:].strip(), tuple(warnings)

    raise ValueError("Could not parse valid binary probability from LLM response")


def parse_numeric_response(text: str) -> tuple[dict[float, float], float, str, tuple[str, ...]]:
    """Return `(percentiles_dict, confidence, summary, warnings)` or raise `ValueError`."""
    warnings: list[str] = []
    obj = extract_json_object(text)
    if obj is not None:
        raw_pct = obj.get("percentiles") if isinstance(obj.get("percentiles"), dict) else obj
        if isinstance(raw_pct, dict):
            parsed: dict[float, float] = {}
            for k, v in raw_pct.items():
                k_clean = str(k).strip().lstrip("pP").rstrip("%")
                if not re.fullmatch(r"\d{1,2}(?:\.\d+)?", k_clean):
                    continue
                try:
                    kf = float(k_clean)
                    if not (0.0 < kf < 100.0):
                        continue
                    num_m = re.search(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?", str(v))
                    if not num_m:
                        continue
                    vf = float(num_m.group(0).replace(",", ""))
                    if math.isfinite(kf) and math.isfinite(vf):
                        parsed[kf] = vf
                except ValueError:
                    continue
            if len(parsed) >= 2:
                conf = _coerce_probability(obj.get("confidence")) or 0.5
                summary = str(obj.get("reasoning_summary") or "").strip()
                return parsed, conf, summary, tuple(warnings)
            warnings.append("json_percentiles_insufficient")

    # Regex fallback matching `Percentile 10: 42.5`, `P50: -12.3`, `10th percentile: $62.5`, or `- **50%**: 71.4`
    parsed_rx: dict[float, float] = {}
    for line in text.splitlines():
        m = re.search(
            r"(?i)(?:percentile\s*|\bp|\*\*|\b)(\d{1,2}(?:\.\d+)?)\s*(?:st|nd|rd|th)?\s*(?:percentile|%)?\**\s*[:=]\s*\$?([-+]?\d+(?:,\d{3})*(?:\.\d+)?)",
            line,
        )
        if m:
            label_chunk = line[: m.start(2)].lower()
            if not any(tok in label_chunk for tok in ("percentile", "%", "p" + m.group(1).split(".")[0])):
                continue
            pf = float(m.group(1))
            if not (0.0 < pf < 100.0):
                continue
            vf = float(m.group(2).replace(",", ""))
            if math.isfinite(vf):
                parsed_rx[pf] = vf
    if len(parsed_rx) >= 2:
        warnings.append("used_regex_percentile_fallback")
        return parsed_rx, 0.45, text[-400:].strip(), tuple(warnings)

    raise ValueError("Could not parse >=2 numeric percentiles from LLM response")


def parse_multiple_choice_response(
    text: str,
    options: Sequence[str],
) -> tuple[dict[str, float], dict[str, float] | None, float, str, tuple[str, ...]]:
    """Return `(option_probs, base_rate_options, confidence, summary, warnings)` or raise `ValueError`."""
    warnings: list[str] = []
    obj = extract_json_object(text)
    if obj is not None and isinstance(obj.get("option_probabilities"), dict):
        raw_map = obj["option_probabilities"]
        norm = lambda s: re.sub(r"[^a-z0-9]+", " ", str(s).strip().lower()).strip()  # noqa: E731
        raw_norm_entries = [(k, norm(k), v) for k, v in raw_map.items()]
        probs: dict[str, float] = {}
        for opt in options:
            matched_val: Any = None
            found = False
            if opt in raw_map:
                matched_val = raw_map[opt]
                found = True
            else:
                opt_n = norm(opt)
                exact_n = [(k, v) for k, kn, v in raw_norm_entries if kn == opt_n]
                if len(exact_n) == 1:
                    matched_val = exact_n[0][1]
                    found = True
                elif opt_n:
                    sub = [(k, v) for k, kn, v in raw_norm_entries if kn and (opt_n in kn or kn in opt_n)]
                    if len(sub) == 1:
                        matched_val = sub[0][1]
                        found = True
            if found:
                pv = _coerce_probability(matched_val)
                if pv is not None:
                    probs[opt] = pv
        if len(probs) == len(options):
            br_map: dict[str, float] | None = None
            raw_br = obj.get("base_rate_options")
            if isinstance(raw_br, dict):
                cand = {}
                br_norm = {norm(k): v for k, v in raw_br.items()}
                for opt in options:
                    rv = raw_br.get(opt) if opt in raw_br else br_norm.get(norm(opt))
                    bv = _coerce_probability(rv)
                    if bv is not None:
                        cand[opt] = bv
                if len(cand) == len(options):
                    br_map = cand
            conf = _coerce_probability(obj.get("confidence")) or 0.5
            summary = str(obj.get("reasoning_summary") or "").strip()
            return probs, br_map, conf, summary, tuple(warnings)
        warnings.append("json_mc_missing_options")

    # Fallback: match `Option: 25%` lines
    fallback: dict[str, float] = {}
    for line in text.splitlines():
        for opt in options:
            if opt in line:
                nums = re.findall(r"([0-9]+(?:\.[0-9]+)?)\s*(%?)", line)
                if nums:
                    val = float(nums[-1][0])
                    if nums[-1][1] or val > 1.0:
                        val /= 100.0
                    if math.isfinite(val) and val >= 0.0:
                        fallback[opt] = val
    if len(fallback) == len(options):
        warnings.append("used_line_regex_mc_fallback")
        return fallback, None, 0.4, text[-400:].strip(), tuple(warnings)

    raise ValueError("Could not parse valid multiple-choice probabilities for all options")
