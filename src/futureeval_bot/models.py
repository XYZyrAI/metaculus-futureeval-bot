"""Typed data models for Metaculus FutureEval forecasting pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal

QuestionType = Literal["binary", "numeric", "discrete", "multiple_choice", "date"]

STANDARD_PERCENTILES: tuple[int, ...] = (1, 5, 10, 20, 40, 50, 60, 80, 90, 95, 99)


def _parse_bound_float(value: Any) -> float | None:
    """Parse numeric bound or ISO date string into float (Unix epoch seconds for dates)."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value).strip()
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        iso = s[:-1] + "+00:00" if s.endswith("Z") else s
        dt = datetime.fromisoformat(iso)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()


@dataclass(frozen=True)
class Question:
    """Normalized representation of a Metaculus question across all supported types."""

    question_id: int
    post_id: int
    title: str
    question_type: QuestionType
    description: str = ""
    resolution_criteria: str = ""
    fine_print: str = ""
    status: str = "open"
    url: str = ""
    scheduled_close_time: str | None = None
    scheduled_resolve_time: str | None = None
    open_time: str | None = None
    unit: str = ""
    # Numeric / discrete / date scaling fields
    lower_bound: float | None = None
    upper_bound: float | None = None
    open_lower_bound: bool = False
    open_upper_bound: bool = False
    zero_point: float | None = None
    inbound_outcome_count: int | None = None
    # Multiple-choice options
    options: tuple[str, ...] = ()
    # Existing bot forecast (if already forecasted on Metaculus)
    already_forecasted: bool = False
    latest_forecast_values: tuple[float, ...] | None = None
    latest_forecast_time: str | None = None
    # Optional tournament / metadata tags
    tournament_id: str | int | None = None
    category: str = ""

    @property
    def cdf_size(self) -> int:
        if self.question_type == "discrete" and self.inbound_outcome_count:
            return int(self.inbound_outcome_count) + 1
        return 201

    @property
    def page_url(self) -> str:
        return self.url or f"https://www.metaculus.com/questions/{self.post_id}/"

    @classmethod
    def from_post_payload(cls, post: dict[str, Any]) -> "Question":
        """Parse a Metaculus API `/api/posts/{id}/` or list result item."""
        q = post.get("question") or {}
        if not q:
            raise ValueError(f"Post {post.get('id')} does not contain a 'question' object")
        scaling = q.get("scaling") or {}
        my_forecasts = q.get("my_forecasts") or {}
        latest = my_forecasts.get("latest") or {}
        latest_values = latest.get("forecast_values")
        q_type = str(q.get("type", "binary")).lower()
        if q_type not in ("binary", "numeric", "discrete", "multiple_choice", "date"):
            raise ValueError(f"Unsupported question type: {q_type!r}")

        lower = scaling.get("range_min")
        upper = scaling.get("range_max")
        zero_point = scaling.get("zero_point")
        inbound = scaling.get("inbound_outcome_count")
        options_raw = q.get("options") or []
        options = tuple(str(o) for o in options_raw)

        return cls(
            question_id=int(q["id"]),
            post_id=int(post["id"]),
            title=str(q.get("title") or post.get("title") or ""),
            question_type=q_type,  # type: ignore[arg-type]
            description=str(q.get("description") or ""),
            resolution_criteria=str(q.get("resolution_criteria") or ""),
            fine_print=str(q.get("fine_print") or ""),
            status=str(q.get("status") or post.get("status") or "open"),
            url=f"https://www.metaculus.com/questions/{post['id']}/",
            scheduled_close_time=q.get("scheduled_close_time") or post.get("scheduled_close_time"),
            scheduled_resolve_time=q.get("scheduled_resolve_time") or post.get("scheduled_resolve_time"),
            open_time=q.get("open_time") or post.get("open_time"),
            unit=str(q.get("unit") or ""),
            lower_bound=_parse_bound_float(lower),
            upper_bound=_parse_bound_float(upper),
            open_lower_bound=bool(q.get("open_lower_bound", False)),
            open_upper_bound=bool(q.get("open_upper_bound", False)),
            zero_point=_parse_bound_float(zero_point),
            inbound_outcome_count=int(inbound) if inbound is not None else None,
            options=options,
            already_forecasted=latest_values is not None,
            latest_forecast_values=tuple(float(v) for v in latest_values) if latest_values is not None else None,
            latest_forecast_time=latest.get("start_time") or latest.get("timestamp"),
        )


@dataclass(frozen=True)
class NewsArticle:
    """Retrieved news or reference snippet with timestamp for cutoff enforcement."""

    title: str
    url: str
    summary: str
    source: str
    published_at: str | None = None
    provider: str = "unknown"
    relevance_score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BaseRateEstimate:
    """Outside-view anchor estimate before inside-view evidence updating."""

    probability: float | None = None
    percentiles: dict[int, float] | None = None
    option_probabilities: dict[str, float] | None = None
    rationale: str = ""
    source: str = "heuristic"


@dataclass(frozen=True)
class ModelForecast:
    """Single model/persona forecast output prior to ensemble pooling."""

    model_name: str
    persona: str
    question_type: QuestionType
    probability: float | None = None
    percentiles: dict[int, float] | None = None
    cdf: tuple[float, ...] | None = None
    option_probabilities: dict[str, float] | None = None
    base_rate_probability: float | None = None
    base_rate_percentiles: dict[float, float] | None = None
    base_rate_cdf: tuple[float, ...] | None = None
    confidence: float = 0.5
    reasoning: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    raw_response: str = ""
    parse_warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class EnsembleForecast:
    """Calibrated ensemble forecast ready for Metaculus payload generation."""

    question_id: int
    post_id: int
    question_type: QuestionType
    probability: float | None = None
    continuous_cdf: tuple[float, ...] | None = None
    option_probabilities: dict[str, float] | None = None
    raw_pool_probability: float | None = None
    raw_pool_options: dict[str, float] | None = None
    model_forecasts: tuple[ModelForecast, ...] = ()
    base_rate: BaseRateEstimate | None = None
    inter_model_spread: float = 0.0
    effective_extremize_d: float = 1.0
    effective_base_rate_alpha: float = 0.0
    horizon_days: float | None = None
    skipped_reason: str | None = None
    total_cost_usd: float = 0.0
    comment_markdown: str = ""
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "question_id": self.question_id,
            "post_id": self.post_id,
            "question_type": self.question_type,
            "probability": self.probability,
            "continuous_cdf_len": len(self.continuous_cdf) if self.continuous_cdf else None,
            "option_probabilities": self.option_probabilities,
            "inter_model_spread": round(self.inter_model_spread, 6),
            "effective_extremize_d": round(self.effective_extremize_d, 6),
            "effective_base_rate_alpha": round(self.effective_base_rate_alpha, 6),
            "horizon_days": self.horizon_days,
            "total_cost_usd": round(self.total_cost_usd, 6),
            "n_models": len(self.model_forecasts),
            "skipped_reason": self.skipped_reason,
            "diagnostics": self.diagnostics,
        }


@dataclass(frozen=True)
class PredictionPayload:
    """Exact Metaculus API `/api/questions/forecast/` single-item payload."""

    question: int
    source: str
    probability_yes: float | None = None
    probability_yes_per_category: dict[str, float] | None = None
    continuous_cdf: list[float] | None = None

    def to_api_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "source": self.source,
            "probability_yes": self.probability_yes,
            "probability_yes_per_category": self.probability_yes_per_category,
            "continuous_cdf": self.continuous_cdf,
        }

    def to_api_batch(self) -> list[dict[str, Any]]:
        """Metaculus expects a JSON array containing forecast objects."""
        return [self.to_api_dict()]


@dataclass
class RunSummary:
    """End-of-run telemetry summary (never contains raw tokens or API keys)."""

    tournament_id: str
    offline_mode: bool
    dry_run: bool
    started_at: str
    finished_at: str = ""
    fetched_count: int = 0
    forecasted_count: int = 0
    submitted_count: int = 0
    skipped_count: int = 0
    failed_count: int = 0
    total_cost_usd: float = 0.0
    spend_cap_triggered: bool = False
    # Mandatory-comment delivery (separate from failed_count: the forecast itself is live)
    comments_posted_count: int = 0
    comments_recovered_count: int = 0  # posted this run from an earlier run's queue
    comments_failed_count: int = 0
    comments_pending_count: int = 0  # still queued when the run ended
    submitted_urls: list[str] = field(default_factory=list)
    skipped_urls: list[str] = field(default_factory=list)
    errors: list[dict[str, str]] = field(default_factory=list)
    payloads: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
