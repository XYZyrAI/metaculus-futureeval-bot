"""Native stdlib Metaculus API v2 client aligned with `Metaculus/metac-bot-template`."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable

from .config import BotConfig, MetaculusOriginError, assert_metaculus_origin
from .distributions import (
    clamp_binary_probability,
    validate_cdf,
    validate_multiple_choice,
)
from .llm_providers import execute_with_retry
from .models import EnsembleForecast, PredictionPayload, Question

HttpFn = Callable[[str, str, dict[str, str], bytes | None, float], tuple[int, str]]


class MetaculusHTTPError(RuntimeError):
    """Metaculus request failed after retries; `status` is 599 for timeouts/dropped connections."""

    def __init__(self, message: str, status: int) -> None:
        super().__init__(message)
        self.status = status

    @property
    def transient(self) -> bool:
        return self.status in (408, 429) or self.status >= 500


class _OriginLockedRedirects(urllib.request.HTTPRedirectHandler):
    """urllib re-sends the Authorization header on redirects, so every hop must be checked."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
        if req.has_header("Authorization"):
            assert_metaculus_origin(newurl)
        if req.get_method() != "GET":
            # urllib would replay a POST as a GET and report a submission that never happened
            raise MetaculusOriginError(f"Refusing HTTP {code} redirect of a {req.get_method()} request")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _default_http_call(
    config: BotConfig,
    method: str,
    url: str,
    headers: dict[str, str],
    body: bytes | None,
    timeout: float,
) -> tuple[int, str]:
    config.assert_online_allowed(url)
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        opener = urllib.request.build_opener(_OriginLockedRedirects())
        with opener.open(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", errors="replace")


def build_prediction_payload(
    question: Question,
    ensemble: EnsembleForecast,
) -> PredictionPayload:
    """Validate calibrated forecast against Metaculus API rules and build payload."""
    if question.question_type == "binary":
        if ensemble.probability is None:
            raise ValueError("Binary ensemble missing probability")
        p = clamp_binary_probability(ensemble.probability)
        return PredictionPayload(
            question=question.question_id,
            source="api",
            probability_yes=round(p, 6),
            probability_yes_per_category=None,
            continuous_cdf=None,
        )
    if question.question_type == "multiple_choice":
        if ensemble.option_probabilities is None:
            raise ValueError("Multiple-choice ensemble missing option_probabilities")
        validate_multiple_choice(ensemble.option_probabilities, question.options)
        return PredictionPayload(
            question=question.question_id,
            source="api",
            probability_yes=None,
            probability_yes_per_category=dict(ensemble.option_probabilities),
            continuous_cdf=None,
        )
    # numeric / discrete / date
    if ensemble.continuous_cdf is None:
        raise ValueError(f"{question.question_type} ensemble missing continuous_cdf")
    cdf_list = list(ensemble.continuous_cdf)
    validate_cdf(
        cdf_list,
        open_lower_bound=question.open_lower_bound,
        open_upper_bound=question.open_upper_bound,
        cdf_size=question.cdf_size,
    )
    return PredictionPayload(
        question=question.question_id,
        source="api",
        probability_yes=None,
        probability_yes_per_category=None,
        continuous_cdf=cdf_list,
    )


class MetaculusClient:
    """Thin native client for Metaculus API v2 (offline-safe & dry-run safe)."""

    def __init__(
        self,
        config: BotConfig,
        http_fn: HttpFn | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config
        self.base_url = config.metaculus_api_base_url.rstrip("/")
        self._http = http_fn or (
            lambda m, u, h, b, t: _default_http_call(self.config, m, u, h, b, t)
        )
        self._sleep = sleep_fn

    def _headers(self, url: str) -> dict[str, str]:
        """Build headers for `url`; the token is attached only for the official origin."""
        headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "User-Agent": self.config.bot_user_agent,
        }
        if self.config.metaculus_token:
            assert_metaculus_origin(url)
            headers["Authorization"] = f"Token {self.config.metaculus_token}"
        return headers

    def list_open_posts(
        self,
        tournament_id: str | int,
        *,
        limit: int = 50,
        max_pages: int = 10,
        include_date: bool = False,
    ) -> list[dict[str, Any]]:
        """List open posts from a tournament with full `next` / offset pagination."""
        self.config.assert_online_allowed(f"{self.base_url}/posts/")
        forecast_types = ["binary", "multiple_choice", "numeric", "discrete"]
        if include_date:
            forecast_types.append("date")

        results: list[dict[str, Any]] = []
        offset = 0
        for _ in range(max_pages):
            params = urllib.parse.urlencode(
                {
                    "limit": limit,
                    "offset": offset,
                    "order_by": "-hotness",
                    "forecast_type": ",".join(forecast_types),
                    "tournaments": str(tournament_id),
                    "statuses": "open",
                    "include_description": "true",
                }
            )
            url = f"{self.base_url}/posts/?{params}"
            status, text = execute_with_retry(
                lambda: self._http("GET", url, self._headers(url), None, self.config.http_timeout_seconds),
                max_retries=self.config.max_retries,
                base_delay_seconds=self.config.retry_base_delay_seconds,
                sleep_fn=self._sleep,
                retry_transport_errors=True,
            )
            if status >= 400:
                raise MetaculusHTTPError(
                    f"Metaculus list_open_posts HTTP {status}: {self.config.redact(text[:300])}", status
                )
            data = json.loads(text)
            page_items = data.get("results") or []
            results.extend(page_items)
            if not data.get("next") or len(page_items) < limit:
                break
            offset += limit
        return results

    def get_post_details(self, post_id: int) -> dict[str, Any]:
        """Fetch full post details (`GET /api/posts/{post_id}/`)."""
        url = f"{self.base_url}/posts/{int(post_id)}/"
        self.config.assert_online_allowed(url)
        status, text = execute_with_retry(
            lambda: self._http("GET", url, self._headers(url), None, self.config.http_timeout_seconds),
            max_retries=self.config.max_retries,
            base_delay_seconds=self.config.retry_base_delay_seconds,
            sleep_fn=self._sleep,
            retry_transport_errors=True,
        )
        if status >= 400:
            raise MetaculusHTTPError(
                f"Metaculus get_post_details({post_id}) HTTP {status}: {self.config.redact(text[:300])}", status
            )
        return json.loads(text)

    def get_question(self, post_id: int) -> Question:
        return Question.from_post_payload(self.get_post_details(post_id))

    @staticmethod
    def is_already_forecasted(post_details: dict[str, Any]) -> bool:
        try:
            fv = post_details["question"]["my_forecasts"]["latest"]["forecast_values"]
            return fv is not None
        except (KeyError, TypeError):
            return False

    def post_prediction(self, payload: PredictionPayload) -> dict[str, Any]:
        """Submit forecast JSON array to `POST /api/questions/forecast/` (respects dry-run gate)."""
        url = f"{self.base_url}/questions/forecast/"
        batch = payload.to_api_batch()
        if not self.config.will_publish:
            return {"dry_run": True, "url": url, "body": batch}
        if not self.config.metaculus_token:
            raise RuntimeError("METACULUS_TOKEN is required for live forecast submission")
        body = json.dumps(batch).encode("utf-8")
        status, text = execute_with_retry(
            lambda: self._http("POST", url, self._headers(url), body, self.config.http_timeout_seconds),
            max_retries=self.config.max_retries,
            base_delay_seconds=self.config.retry_base_delay_seconds,
            sleep_fn=self._sleep,
            retry_transport_errors=True,
        )
        if status >= 400:
            raise MetaculusHTTPError(
                f"Metaculus post_prediction HTTP {status}: {self.config.redact(text[:300])}", status
            )
        return {"dry_run": False, "status": status, "url": url}

    def post_comment(
        self,
        post_id: int,
        comment_text: str,
        *,
        is_private: bool = True,
        included_forecast: bool = True,
    ) -> dict[str, Any]:
        """Post forecast rationale comment to `POST /api/comments/create/` (uses `post_id`)."""
        url = f"{self.base_url}/comments/create/"
        payload = {
            "text": comment_text,
            "parent": None,
            "included_forecast": included_forecast,
            "is_private": is_private,
            "on_post": int(post_id),
        }
        if not self.config.will_publish:
            return {"dry_run": True, "url": url, "body": payload}
        if not self.config.metaculus_token:
            raise RuntimeError("METACULUS_TOKEN is required for live comment submission")
        body = json.dumps(payload).encode("utf-8")
        status, text = execute_with_retry(
            lambda: self._http("POST", url, self._headers(url), body, self.config.http_timeout_seconds),
            max_retries=self.config.max_retries,
            base_delay_seconds=self.config.retry_base_delay_seconds,
            sleep_fn=self._sleep,
            retry_transport_errors=True,
        )
        if status >= 400:
            raise MetaculusHTTPError(
                f"Metaculus post_comment HTTP {status}: {self.config.redact(text[:300])}", status
            )
        return {"dry_run": False, "status": status, "url": url}
