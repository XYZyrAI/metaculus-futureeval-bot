"""Multi-model diverse forecasting ensemble orchestrator."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Mapping, Sequence
from urllib.parse import urlsplit

from .calibration import (
    CalibrationParams,
    calibrate_binary,
    calibrate_multiple_choice,
    calibrate_numeric_cdf,
)
from .config import DailyBudgetExceededError, SpendCapExceededError
from .distributions import (
    build_numeric_cdf,
    clamp_binary_probability,
    normalize_multiple_choice,
    repair_percentile_inversions,
)
from .llm_providers import (
    LLMProvider,
    parse_base_rate_percentiles,
    parse_binary_response,
    parse_multiple_choice_response,
    parse_numeric_response,
)
from .models import (
    BaseRateEstimate,
    EnsembleForecast,
    ModelForecast,
    NewsArticle,
    Question,
)
from .prompts import (
    build_binary_prompt,
    build_multiple_choice_prompt,
    build_numeric_prompt,
    sanitize_untrusted_text,
)
from .retrieval import parse_timestamp

DEFAULT_PERSONAS: tuple[str, ...] = (
    "outside_view_anchor",
    "evidence_bayesian",
    "adversarial_contrarian",
)


def compute_horizon_days(question: Question, now: datetime | None = None) -> float | None:
    close_dt = parse_timestamp(question.scheduled_close_time)
    if close_dt is None:
        return None
    ref = now or datetime.now(timezone.utc)
    if ref.tzinfo is None:
        ref = ref.replace(tzinfo=timezone.utc)
    delta = (close_dt - ref).total_seconds() / 86400.0
    return max(0.0, delta)


# ---- Numeric path shared verbatim by the live bot and scripts/run_backtest.py ----

def build_question_cdf(question: Question, percentiles: Mapping[float, float]) -> list[float]:
    """Build one model's (or one base rate's) CDF on the question's own grid."""
    if question.lower_bound is None or question.upper_bound is None:
        raise ValueError("Numeric/discrete/date question missing bounds")
    return build_numeric_cdf(
        percentiles=percentiles,
        lower_bound=question.lower_bound,
        upper_bound=question.upper_bound,
        open_lower_bound=question.open_lower_bound,
        open_upper_bound=question.open_upper_bound,
        zero_point=question.zero_point,
        cdf_size=question.cdf_size,
        use_pchip=True,
        tail_mix_weight=0.0,
    )


def pool_numeric_forecast(
    question: Question,
    model_cdfs: Sequence[Sequence[float]],
    *,
    base_rate_cdfs: Sequence[Sequence[float]] = (),
    horizon_days: float | None = None,
    params: CalibrationParams | None = None,
) -> dict[str, object]:
    """Pool and calibrate numeric CDFs, anchored on the mean base-rate CDF when any exist."""
    base_cdf = (
        [sum(col) / len(base_rate_cdfs) for col in zip(*base_rate_cdfs, strict=True)]
        if base_rate_cdfs
        else None
    )
    return calibrate_numeric_cdf(
        model_cdfs,
        open_lower_bound=question.open_lower_bound,
        open_upper_bound=question.open_upper_bound,
        base_rate_cdf=base_cdf,
        horizon_days=horizon_days,
        params=params,
    )


def _format_comment(
    question: Question,
    ensemble: EnsembleForecast,
    articles: Sequence[NewsArticle],
) -> str:
    lines: list[str] = [
        f"## FutureEval Calibrated Forecast ({question.question_type})",
        "",
        f"- Models used: {len(ensemble.model_forecasts)}",
        f"- Horizon (days): {f'{ensemble.horizon_days:.1f}' if ensemble.horizon_days is not None else 'unknown'}",
        f"- Inter-model spread: {ensemble.inter_model_spread:.4f}",
        f"- Effective base-rate alpha: {ensemble.effective_base_rate_alpha:.3f}",
        f"- Effective extremize/temp d: {ensemble.effective_extremize_d:.3f}",
        f"- Articles retrieved: {len(articles)}",
    ]
    if ensemble.question_type == "binary" and ensemble.probability is not None:
        lines.append(f"- Final calibrated probability: {ensemble.probability * 100:.2f}%")
    elif ensemble.question_type == "multiple_choice" and ensemble.option_probabilities:
        lines.append("- Final option probabilities:")
        for opt, p in ensemble.option_probabilities.items():
            lines.append(f"  - {opt}: {p * 100:.2f}%")
    elif ensemble.continuous_cdf:
        lines.append(f"- Final CDF length: {len(ensemble.continuous_cdf)}")
        lines.append(
            f"- Tail bounds check: cdf[0]={ensemble.continuous_cdf[0]:.5f}, cdf[-1]={ensemble.continuous_cdf[-1]:.5f}"
        )

    lines.append("")
    lines.append("### Model Panel Rationales")
    for mf in ensemble.model_forecasts:
        lines.append(f"- **{mf.model_name}** ({mf.persona}): {mf.reasoning or '(no summary)'}")

    if articles:
        lines.append("")
        lines.append("### Key Retrieved Sources")
        for art in articles[:5]:
            safe_title = sanitize_untrusted_text(art.title, max_chars=200).replace("[", "(").replace("]", ")")
            safe_source = sanitize_untrusted_text(art.source, max_chars=80)
            url_raw = str(art.url or "").strip()
            scheme = urlsplit(url_raw).scheme.lower() if url_raw else ""
            if scheme in ("http", "https") and not any(ch.isspace() or ch in "()<>" for ch in url_raw):
                lines.append(f"- [{safe_title}]({url_raw}) ({safe_source})")
            else:
                lines.append(f"- {safe_title} ({safe_source})")

    return "\n".join(lines)


class EnsembleForecaster:
    """Runs diverse model/persona panel and applies statistical calibration."""

    def __init__(
        self,
        providers: Sequence[LLMProvider],
        params: CalibrationParams | None = None,
        personas: Sequence[str] = DEFAULT_PERSONAS,
        mode: str = "ensemble",
    ) -> None:
        if not providers:
            raise ValueError("At least one LLM provider is required")
        self.providers = list(providers)
        self.params = params or CalibrationParams()
        self.personas = list(personas)
        norm_mode = (mode or "ensemble").strip().lower()
        self.mode = norm_mode if norm_mode in ("ensemble", "fallback") else "ensemble"

    def _slot_assignments(self) -> list[tuple[LLMProvider, str]]:
        if self.mode == "fallback":
            return [
                (provider, self.personas[idx % len(self.personas)])
                for idx, provider in enumerate(self.providers)
            ]
        # Always run at least 3 diverse persona slots when 1-2 models are available
        n_slots = max(len(self.providers), min(3, len(self.personas)))
        assignments: list[tuple[LLMProvider, str]] = []
        for idx in range(n_slots):
            provider = self.providers[idx % len(self.providers)]
            persona = self.personas[idx % len(self.personas)]
            assignments.append((provider, persona))
        return assignments

    def forecast(
        self,
        question: Question,
        articles: Sequence[NewsArticle] = (),
        *,
        now: datetime | None = None,
    ) -> EnsembleForecast:
        horizon_days = compute_horizon_days(question, now=now)
        today_str = (now or datetime.now(timezone.utc)).strftime("%Y-%m-%d")
        slots = self._slot_assignments()
        model_forecasts: list[ModelForecast] = []
        mc_base_rates: list[dict[str, float]] = []
        errors: list[str] = []
        daily_budget_error: DailyBudgetExceededError | None = None

        for provider, persona in slots:
            try:
                if question.question_type == "binary":
                    prompt = build_binary_prompt(question, articles, persona=persona, today=today_str)
                    resp = provider.complete(prompt)
                    raw_p, raw_br, conf, summary, warnings = parse_binary_response(resp.text)
                    p = clamp_binary_probability(raw_p, self.params.binary_min_prob, self.params.binary_max_prob)
                    br = (
                        clamp_binary_probability(raw_br, self.params.binary_min_prob, self.params.binary_max_prob)
                        if raw_br is not None
                        else None
                    )
                    model_forecasts.append(
                        ModelForecast(
                            model_name=resp.model,
                            persona=persona,
                            question_type="binary",
                            probability=p,
                            base_rate_probability=br,
                            confidence=conf,
                            reasoning=summary,
                            input_tokens=resp.input_tokens,
                            output_tokens=resp.output_tokens,
                            cost_usd=resp.cost_usd,
                            raw_response=resp.text,
                            parse_warnings=warnings,
                        )
                    )
                elif question.question_type in ("numeric", "discrete", "date"):
                    if question.lower_bound is None or question.upper_bound is None:
                        raise ValueError("Numeric/discrete/date question missing bounds")
                    prompt = build_numeric_prompt(question, articles, persona=persona, today=today_str)
                    resp = provider.complete(prompt)
                    bounds = (question.lower_bound, question.upper_bound)
                    pcts, conf, summary, warnings = parse_numeric_response(
                        resp.text, unit=question.unit, bounds=bounds, truncated=resp.truncated
                    )
                    int_pcts = {int(round(k)): float(v) for k, v in pcts.items()}
                    cdf = build_question_cdf(question, pcts)
                    # The outside view is optional: a bad one is dropped, never the forecast
                    br_pcts = parse_base_rate_percentiles(resp.text, unit=question.unit, bounds=bounds)
                    br_cdf: tuple[float, ...] | None = None
                    if br_pcts is not None:
                        try:
                            br_pcts = repair_percentile_inversions(br_pcts)
                            br_cdf = tuple(build_question_cdf(question, br_pcts))
                        except ValueError:
                            br_pcts = None
                            warnings = (*warnings, "ignored_invalid_base_rate_percentiles")
                    model_forecasts.append(
                        ModelForecast(
                            model_name=resp.model,
                            persona=persona,
                            question_type=question.question_type,
                            percentiles=int_pcts,
                            cdf=tuple(cdf),
                            base_rate_percentiles=br_pcts,
                            base_rate_cdf=br_cdf,
                            confidence=conf,
                            reasoning=summary,
                            input_tokens=resp.input_tokens,
                            output_tokens=resp.output_tokens,
                            cost_usd=resp.cost_usd,
                            raw_response=resp.text,
                            parse_warnings=warnings,
                        )
                    )
                elif question.question_type == "multiple_choice":
                    if len(question.options) < 2:
                        raise ValueError("Multiple-choice question requires >= 2 options")
                    prompt = build_multiple_choice_prompt(question, articles, persona=persona, today=today_str)
                    resp = provider.complete(prompt)
                    opt_probs, br_opts, conf, summary, warnings = parse_multiple_choice_response(
                        resp.text, question.options
                    )
                    normed_opts = normalize_multiple_choice(
                        opt_probs,
                        options=question.options,
                        min_prob=self.params.mc_min_prob,
                        max_prob=self.params.mc_max_prob,
                    )
                    model_forecasts.append(
                        ModelForecast(
                            model_name=resp.model,
                            persona=persona,
                            question_type="multiple_choice",
                            option_probabilities=normed_opts,
                            confidence=conf,
                            reasoning=summary,
                            input_tokens=resp.input_tokens,
                            output_tokens=resp.output_tokens,
                            cost_usd=resp.cost_usd,
                            raw_response=resp.text,
                            parse_warnings=warnings,
                        )
                    )
                    if br_opts is not None:
                        mc_base_rates.append(
                            normalize_multiple_choice(
                                br_opts,
                                options=question.options,
                                min_prob=self.params.mc_min_prob,
                                max_prob=self.params.mc_max_prob,
                            )
                        )
                else:
                    raise ValueError(f"Unsupported question type: {question.question_type}")
            except DailyBudgetExceededError as exc:
                daily_budget_error = exc
                errors.append(f"{provider.model_name}/{persona}: DailyBudgetExceededError: {exc}")
                continue
            except SpendCapExceededError:
                raise
            except Exception as exc:
                errors.append(f"{provider.model_name}/{persona}: {type(exc).__name__}: {exc}")
                continue
            if self.mode == "fallback" and len(model_forecasts) >= 1:
                break

        if not model_forecasts:
            if daily_budget_error is not None:
                raise daily_budget_error
            raise RuntimeError(
                f"All ensemble slots failed for question {question.question_id}: {'; '.join(errors)}"
            )

        total_cost = sum(mf.cost_usd for mf in model_forecasts)

        if question.question_type == "binary":
            probs = [mf.probability for mf in model_forecasts if mf.probability is not None]
            base_rates = [mf.base_rate_probability for mf in model_forecasts if mf.base_rate_probability is not None]
            br_est = (sum(base_rates) / len(base_rates)) if base_rates else None
            cal = calibrate_binary(
                probs,
                base_rate=br_est,
                horizon_days=horizon_days,
                params=self.params,
            )
            ens = EnsembleForecast(
                question_id=question.question_id,
                post_id=question.post_id,
                question_type="binary",
                probability=float(cal["probability"]),
                raw_pool_probability=float(cal["raw_pool_probability"]),
                model_forecasts=tuple(model_forecasts),
                base_rate=BaseRateEstimate(probability=br_est, source="panel_outside_view") if br_est is not None else None,
                inter_model_spread=float(cal["inter_model_spread"]),
                effective_extremize_d=float(cal["effective_d"]),
                effective_base_rate_alpha=float(cal["effective_alpha"]),
                horizon_days=horizon_days,
                total_cost_usd=total_cost,
                diagnostics={"slot_errors": [e for e in errors if e]},
            )
        elif question.question_type in ("numeric", "discrete", "date"):
            cdfs = [mf.cdf for mf in model_forecasts if mf.cdf is not None]
            br_cdfs = [mf.base_rate_cdf for mf in model_forecasts if mf.base_rate_cdf is not None]
            cal = pool_numeric_forecast(
                question,
                cdfs,
                base_rate_cdfs=br_cdfs,
                horizon_days=horizon_days,
                params=self.params,
            )
            ens = EnsembleForecast(
                question_id=question.question_id,
                post_id=question.post_id,
                question_type=question.question_type,
                continuous_cdf=tuple(cal["continuous_cdf"]),  # type: ignore[arg-type]
                model_forecasts=tuple(model_forecasts),
                inter_model_spread=float(cal["inter_model_spread"]),
                effective_base_rate_alpha=float(cal["effective_alpha"]),
                horizon_days=horizon_days,
                total_cost_usd=total_cost,
                diagnostics={
                    "tail_mix_weight": round(float(cal["tail_mix_weight"]), 4),
                    "n_base_rate_cdfs": len(br_cdfs),
                    "slot_errors": [e for e in errors if e],
                },
            )
        else:
            dists = [mf.option_probabilities for mf in model_forecasts if mf.option_probabilities is not None]
            mc_br: dict[str, float] | None = None
            if mc_base_rates:
                avg_br = {
                    opt: sum(d[opt] for d in mc_base_rates) / len(mc_base_rates)
                    for opt in question.options
                }
                mc_br = normalize_multiple_choice(
                    avg_br,
                    options=question.options,
                    min_prob=self.params.mc_min_prob,
                    max_prob=self.params.mc_max_prob,
                )
            cal = calibrate_multiple_choice(
                dists,
                options=question.options,
                base_rate=mc_br,
                horizon_days=horizon_days,
                params=self.params,
            )
            ens = EnsembleForecast(
                question_id=question.question_id,
                post_id=question.post_id,
                question_type="multiple_choice",
                option_probabilities=cal["option_probabilities"],  # type: ignore[arg-type]
                raw_pool_options=cal["raw_pool_options"],  # type: ignore[arg-type]
                model_forecasts=tuple(model_forecasts),
                base_rate=BaseRateEstimate(option_probabilities=mc_br, source="panel_outside_view") if mc_br is not None else None,
                inter_model_spread=float(cal["inter_model_spread"]),
                effective_extremize_d=float(cal["effective_d"]),
                effective_base_rate_alpha=float(cal["effective_alpha"]),
                horizon_days=horizon_days,
                total_cost_usd=total_cost,
                diagnostics={"slot_errors": [e for e in errors if e]},
            )

        comment = _format_comment(question, ens, articles)
        return EnsembleForecast(
            **{**ens.__dict__, "comment_markdown": comment},
        )
