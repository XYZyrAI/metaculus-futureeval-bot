"""Main forecasting bot runner orchestrating fetch, dedup, retrieval, ensemble, calibration, and submit."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence

from .calibration import (
    CalibrationParams,
    should_update_binary,
    should_update_cdf,
    should_update_mc,
)
from .config import BotConfig, SpendCapExceededError
from .ensemble import EnsembleForecaster, compute_horizon_days
from .llm_providers import SpendGuard, build_provider_panel
from .metaculus_client import MetaculusClient, MetaculusHTTPError, build_prediction_payload
from .models import NewsArticle, Question, RunSummary, _parse_bound_float
from .retrieval import RetrievalChain, parse_timestamp
from .state import AuditLogger, StateStore


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def default_offline_questions() -> list[Question]:
    """Built-in offline smoke-test fixtures covering all Metaculus FutureEval question types."""
    return [
        Question(
            question_id=900001,
            post_id=800001,
            title="[OFFLINE SAMPLE] Will a major central bank cut policy rates by >= 25 bps before Q3 2027?",
            question_type="binary",
            description="Synthetic offline smoke-test fixture (zero lookahead, not a live Metaculus question).",
            resolution_criteria="Resolves Yes if target bank reduces its main policy rate by at least 25 bps.",
            scheduled_close_time="2027-06-30T00:00:00Z",
            tournament_id="offline-smoke",
        ),
        Question(
            question_id=900002,
            post_id=800002,
            title="[OFFLINE SAMPLE] Global AI lab flagship benchmark score in H1 2027 (0-100 scale)?",
            question_type="numeric",
            description="Linear open-bounded numeric smoke-test fixture.",
            resolution_criteria="Percentage accuracy on standardized evaluation suite.",
            scheduled_close_time="2027-06-15T00:00:00Z",
            lower_bound=40.0,
            upper_bound=95.0,
            open_lower_bound=True,
            open_upper_bound=True,
            unit="%",
            tournament_id="offline-smoke",
        ),
        Question(
            question_id=900003,
            post_id=800003,
            title="[OFFLINE SAMPLE] Quarterly revenue index (log-scaled, open bounds)?",
            question_type="numeric",
            description="Log-scaled numeric fixture with zero_point=0.",
            resolution_criteria="Reported revenue index value.",
            scheduled_close_time="2027-04-30T00:00:00Z",
            lower_bound=10.0,
            upper_bound=1000.0,
            open_lower_bound=True,
            open_upper_bound=True,
            zero_point=0.0,
            unit="index",
            tournament_id="offline-smoke",
        ),
        Question(
            question_id=900004,
            post_id=800004,
            title="[OFFLINE SAMPLE] Number of orbital launches by Provider X in Q2 2027?",
            question_type="discrete",
            description="Discrete numeric fixture with inbound_outcome_count=20.",
            resolution_criteria="Count of completed orbital launch attempts.",
            scheduled_close_time="2027-06-30T00:00:00Z",
            lower_bound=0.0,
            upper_bound=20.0,
            open_lower_bound=False,
            open_upper_bound=True,
            inbound_outcome_count=20,
            unit="launches",
            tournament_id="offline-smoke",
        ),
        Question(
            question_id=900005,
            post_id=800005,
            title="[OFFLINE SAMPLE] Which energy source leads net new capacity additions in 2027?",
            question_type="multiple_choice",
            description="Multiple-choice simplex smoke-test fixture.",
            resolution_criteria="Highest net GW capacity addition in annual report.",
            scheduled_close_time="2027-12-31T00:00:00Z",
            options=("Solar", "Wind", "Battery Storage", "Natural Gas"),
            tournament_id="offline-smoke",
        ),
    ]


def default_offline_news() -> dict[str, list[NewsArticle]]:
    return {
        "__default__": [
            NewsArticle(
                title="Macro outlook steady amid moderate inflation readings",
                url="https://example.org/offline-fixture-macro",
                summary="Offline deterministic fixture article illustrating structured retrieval input.",
                source="offline-fixture",
                published_at="2026-12-20T12:00:00Z",
                provider="mock",
            ),
            NewsArticle(
                title="Historical benchmark gains show gradual diminishing returns",
                url="https://example.org/offline-fixture-tech",
                summary="Offline deterministic fixture article summarizing base-rate persistence.",
                source="offline-fixture",
                published_at="2026-12-22T09:00:00Z",
                provider="mock",
            ),
        ]
    }


def load_questions_from_file(path: str | Path) -> list[Question]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    items = raw if isinstance(raw, list) else raw.get("questions") or raw.get("results") or []
    questions: list[Question] = []
    for item in items:
        if "question" in item and isinstance(item["question"], dict):
            questions.append(Question.from_post_payload(item))
        else:
            q_type = str(item.get("question_type") or item.get("type") or "binary").lower()
            options = tuple(str(o) for o in (item.get("options") or ()))
            scaling = item.get("scaling") if isinstance(item.get("scaling"), dict) else {}
            raw_lower = item.get("lower_bound") if item.get("lower_bound") is not None else scaling.get("range_min")
            raw_upper = item.get("upper_bound") if item.get("upper_bound") is not None else scaling.get("range_max")
            raw_zp = item.get("zero_point") if item.get("zero_point") is not None else scaling.get("zero_point")
            raw_inbound = (
                item.get("inbound_outcome_count")
                if item.get("inbound_outcome_count") is not None
                else scaling.get("inbound_outcome_count")
            )
            raw_open_lo = (
                item.get("open_lower_bound")
                if "open_lower_bound" in item
                else scaling.get("open_lower_bound", False)
            )
            raw_open_hi = (
                item.get("open_upper_bound")
                if "open_upper_bound" in item
                else scaling.get("open_upper_bound", False)
            )
            qid = item.get("question_id") if item.get("question_id") is not None else item["id"]
            questions.append(
                Question(
                    question_id=int(qid),
                    post_id=int(item.get("post_id", qid)),
                    title=str(item["title"]),
                    question_type=q_type,  # type: ignore[arg-type]
                    description=str(item.get("description") or ""),
                    resolution_criteria=str(item.get("resolution_criteria") or ""),
                    fine_print=str(item.get("fine_print") or ""),
                    scheduled_close_time=item.get("scheduled_close_time") or item.get("close_time") or item.get("cutoff_time"),
                    scheduled_resolve_time=item.get("scheduled_resolve_time") or item.get("resolve_time"),
                    unit=str(item.get("unit") or ""),
                    lower_bound=_parse_bound_float(raw_lower),
                    upper_bound=_parse_bound_float(raw_upper),
                    open_lower_bound=bool(raw_open_lo),
                    open_upper_bound=bool(raw_open_hi),
                    zero_point=_parse_bound_float(raw_zp),
                    inbound_outcome_count=int(raw_inbound) if raw_inbound is not None else None,
                    options=options,
                    already_forecasted=bool(item.get("already_forecasted", False)),
                    tournament_id=item.get("tournament_id"),
                )
            )
    return questions


def _parse_forecast_time(value: Any) -> datetime | None:
    """Parse a server forecast time given as epoch seconds or as a timestamp string."""
    try:
        return datetime.fromtimestamp(float(value), tz=timezone.utc)
    except (TypeError, ValueError, OverflowError, OSError):
        return parse_timestamp(value)


def _hours_since(iso_ts: str | None, now: datetime) -> float | None:
    dt = parse_timestamp(iso_ts)
    if dt is None:
        return None
    return max(0.0, (now - dt).total_seconds() / 3600.0)


class FutureEvalBot:
    """End-to-end calibrated forecasting runner with strict safety guardrails."""

    def __init__(
        self,
        config: BotConfig,
        *,
        client: MetaculusClient | None = None,
        retrieval: RetrievalChain | None = None,
        forecaster: EnsembleForecaster | None = None,
        state_store: StateStore | None = None,
        audit_logger: AuditLogger | None = None,
        calibration_params: CalibrationParams | None = None,
        spend_guard: SpendGuard | None = None,
    ) -> None:
        self.config = config
        self.state = state_store or StateStore(config.state_file)
        self.spend_guard = spend_guard or SpendGuard(
            config.max_spend_usd_per_run,
            max_spend_usd_per_day=config.max_spend_usd_per_day,
            ledger=self.state,
        )
        self.client = client or MetaculusClient(config)
        self.retrieval = retrieval or RetrievalChain.from_config(
            config, mock_fixtures=default_offline_news() if config.offline_mode else None
        )
        self.calibration_params = calibration_params or CalibrationParams.from_profile(
            config.calibration_profile,
            min_update_delta_binary=config.min_update_delta_binary,
            min_update_delta_mc=config.min_update_delta_mc,
            min_update_delta_cdf=config.min_update_delta_cdf,
        )
        if forecaster is not None:
            self.forecaster = forecaster
        else:
            providers = build_provider_panel(config, self.spend_guard)
            if not providers:
                raise RuntimeError(
                    "No LLM provider configured. Set OPENROUTER_API_KEY / OPENAI_API_KEY / "
                    "ANTHROPIC_API_KEY / GEMINI_API_KEY (or use --offline for local mock mode)."
                )
            self.forecaster = EnsembleForecaster(
                providers,
                params=self.calibration_params,
                mode=config.ensemble_mode,
            )
        self.audit = audit_logger or AuditLogger(config.audit_log_file, secrets=config.all_secret_values)

    def _should_skip_existing(self, question: Question, now: datetime) -> str | None:
        """Check server-side + local state dedup before spending tokens."""
        if not self.config.skip_already_forecasted:
            return None
        if question.already_forecasted:
            age_h = _hours_since(question.latest_forecast_time, now)
            if age_h is None or age_h < self.config.reforecast_hours:
                return "already_forecasted_on_metaculus"
        local = self.state.get_last_forecast(question.question_id)
        if local and local.get("submitted"):
            age_h = _hours_since(local.get("updated_at"), now)
            if age_h is None or age_h < self.config.reforecast_hours:
                return "already_forecasted_in_local_state"
        return None

    def _passes_hysteresis(
        self,
        question: Question,
        new_prob: float | None,
        new_opts: dict[str, float] | None,
        new_cdf: Sequence[float] | None,
        now: datetime,
    ) -> bool:
        local = self.state.get_last_forecast(question.question_id)
        if not local or not local.get("submitted"):
            return True
        horizon_days = compute_horizon_days(question, now=now)
        hours_to_close = horizon_days * 24.0 if horizon_days is not None else None
        prev_val = local.get("summary_value")
        if question.question_type == "binary" and isinstance(prev_val, (int, float)) and new_prob is not None:
            return should_update_binary(
                float(prev_val),
                new_prob,
                min_delta=self.calibration_params.min_update_delta_binary,
                hours_to_close=hours_to_close,
                urgent_hours=self.calibration_params.urgent_reforecast_hours,
            )
        if question.question_type == "multiple_choice" and isinstance(prev_val, dict) and new_opts is not None:
            return should_update_mc(
                prev_val,
                new_opts,
                min_l1_delta=self.calibration_params.min_update_delta_mc,
                hours_to_close=hours_to_close,
                urgent_hours=self.calibration_params.urgent_reforecast_hours,
            )
        if question.question_type in ("numeric", "discrete", "date") and isinstance(prev_val, list) and new_cdf is not None:
            return should_update_cdf(
                prev_val,
                new_cdf,
                min_ks_delta=self.calibration_params.min_update_delta_cdf,
                hours_to_close=hours_to_close,
                urgent_hours=self.calibration_params.urgent_reforecast_hours,
            )
        return True

    def _deliver_comment(self, record: dict[str, Any], summary: RunSummary, *, recovered: bool) -> bool:
        """Post one owed comment and persist the outcome. Returns False only if Metaculus looks down.

        Never raises for a delivery failure: the forecast is already live, so the comment
        stays queued and the failure is counted.
        """
        qid, post_id = int(record["question_id"]), int(record["post_id"])
        try:
            resp = self.client.post_comment(
                post_id,
                record["pending_comment"],
                is_private=self.config.comment_is_private,
                included_forecast=True,
            )
            if resp.get("dry_run", True):
                raise RuntimeError("comment was not sent (client is in dry-run mode)")
        except Exception as exc:
            msg = self.config.redact(f"{type(exc).__name__}: {exc}")
            self.state.mark_comment(qid, posted=False, error=msg)
            summary.comments_failed_count += 1
            summary.errors.append({"question_id": str(qid), "error": f"comment not posted (queued): {msg}"})
            self.audit.log(
                "comment_failed",
                question_id=qid,
                post_id=post_id,
                attempts=int(record.get("comment_attempts") or 0) + 1,
                error=msg,
            )
            return not (isinstance(exc, MetaculusHTTPError) and exc.transient)
        self.state.mark_comment(qid, posted=True)
        summary.comments_posted_count += 1
        if recovered:
            summary.comments_recovered_count += 1
        self.audit.log("comment_posted", question_id=qid, post_id=post_id, recovered=recovered)
        return True

    def _confirm_interrupted_submissions(self, summary: RunSummary) -> None:
        """Queue the comment of any forecast that went live without its result being recorded."""
        for intent in self.state.submission_intents():
            qid = int(intent["question_id"])
            try:
                question = self.client.get_question(int(intent["post_id"]))
            except Exception as exc:
                msg = self.config.redact(f"{type(exc).__name__}: {exc}")
                summary.errors.append({"question_id": str(qid), "error": f"submission unconfirmed: {msg}"})
                self.audit.log("submission_unconfirmed", question_id=qid, error=msg)
                continue
            created = parse_timestamp(intent["created_at"])
            live_at = _parse_forecast_time(question.latest_forecast_time)
            # 5 minutes of clock skew; an older server forecast is not the one this intent made
            is_ours = question.already_forecasted and (
                live_at is None or created is None or live_at >= created - timedelta(minutes=5)
            )
            self.audit.log("submission_intent_resolved", question_id=qid, went_live=is_ours)
            if is_ours:
                self.state.record_forecast(
                    question_id=qid,
                    post_id=int(intent["post_id"]),
                    question_type=intent["question_type"],
                    summary_value=intent["summary_value"],
                    submitted=True,
                    tournament_id=intent.get("tournament_id"),
                    pending_comment=intent["pending_comment"],
                )
            else:
                self.state.discard_submission_intent(qid)

    def _flush_pending_comments(self, summary: RunSummary) -> None:
        """Deliver comments owed from earlier runs, before any question can be skipped."""
        self._confirm_interrupted_submissions(summary)
        for record in self.state.pending_comments():
            if not self._deliver_comment(record, summary, recovered=True):
                break  # Metaculus is down or throttling: keep the rest queued for the next run

    def run(
        self,
        *,
        questions: Sequence[Question] | None = None,
        question_id: int | None = None,
        max_questions: int | None = None,
        now: datetime | None = None,
    ) -> RunSummary:
        ref_now = now or datetime.now(timezone.utc)
        active_tournament = self.config.resolve_tournament_id(ref_now)
        summary = RunSummary(
            tournament_id=active_tournament,
            offline_mode=self.config.offline_mode,
            dry_run=not self.config.will_publish,
            started_at=_utc_now_iso(),
        )
        self.audit.log("run_start", config=self.config.to_safe_dict(), active_tournament_id=active_tournament)

        comments_live = self.config.will_publish and self.config.enable_post_comment
        if comments_live:
            self._flush_pending_comments(summary)

        # Resolve target questions
        if questions is not None:
            q_list = list(questions)
        elif question_id is not None:
            if self.config.offline_mode:
                q_list = [q for q in default_offline_questions() if q.question_id == question_id or q.post_id == question_id]
                if not q_list:
                    raise RuntimeError(f"Question {question_id} not found in offline sample fixtures")
            else:
                q_list = [self.client.get_question(question_id)]
        elif self.config.offline_mode:
            q_list = default_offline_questions()
        else:
            posts = self.client.list_open_posts(active_tournament)
            q_list = []
            for p in posts:
                if not p.get("question"):
                    continue
                try:
                    # Fetch full details when server-side dedup fields might be omitted
                    q_list.append(Question.from_post_payload(p))
                except ValueError as exc:
                    summary.errors.append(
                        {"question_id": str(p.get("id")), "error": self.config.redact(str(exc))}
                    )

        limit = max_questions if max_questions is not None else self.config.max_questions_per_run
        q_list = q_list[: max(0, limit)]
        summary.fetched_count = len(q_list)

        for question in q_list:
            skip_reason = self._should_skip_existing(question, ref_now)
            if skip_reason:
                summary.skipped_count += 1
                summary.skipped_urls.append(question.page_url)
                self.audit.log("question_skipped", question_id=question.question_id, reason=skip_reason)
                continue

            try:
                articles, retrieval_warnings = self.retrieval.retrieve(question)
                if retrieval_warnings:
                    self.audit.log(
                        "retrieval_warning",
                        question_id=question.question_id,
                        warnings=retrieval_warnings,
                    )
                ensemble = self.forecaster.forecast(question, articles=articles, now=ref_now)
                payload = build_prediction_payload(question, ensemble)

                # Hysteresis check against previously submitted state
                if not self._passes_hysteresis(
                    question,
                    ensemble.probability,
                    ensemble.option_probabilities,
                    ensemble.continuous_cdf,
                    ref_now,
                ):
                    summary.skipped_count += 1
                    summary.skipped_urls.append(question.page_url)
                    self.audit.log(
                        "question_skipped",
                        question_id=question.question_id,
                        reason="below_hysteresis_threshold",
                    )
                    continue

                summary_value: Any = (
                    ensemble.probability
                    if question.question_type == "binary"
                    else ensemble.option_probabilities
                    if question.question_type == "multiple_choice"
                    else list(ensemble.continuous_cdf or ())
                )
                record_fields: dict[str, Any] = {
                    "post_id": question.post_id,
                    "question_type": question.question_type,
                    "summary_value": summary_value,
                    "tournament_id": question.tournament_id or active_tournament,
                    "pending_comment": ensemble.comment_markdown if comments_live else None,
                }
                if comments_live:
                    self.state.record_submission_intent(question.question_id, **record_fields)
                pred_resp = self.client.post_prediction(payload)
                submitted = not pred_resp.get("dry_run", True)
                # Persist before the comment POST: from here on the forecast is live and owes one
                self.state.record_forecast(question.question_id, submitted=submitted, **record_fields)

                summary.forecasted_count += 1
                if submitted:
                    summary.submitted_count += 1
                summary.submitted_urls.append(question.page_url)
                summary.payloads.append(payload.to_api_dict())
                comment_posted = False
                if submitted and comments_live:
                    before = summary.comments_posted_count
                    self._deliver_comment(
                        {"question_id": question.question_id, **record_fields}, summary, recovered=False
                    )
                    comment_posted = summary.comments_posted_count > before
                self.audit.log(
                    "question_forecasted",
                    question_id=question.question_id,
                    post_id=question.post_id,
                    submitted=submitted,
                    dry_run=not submitted,
                    ensemble=ensemble.to_summary_dict(),
                    comment_posted=comment_posted,
                )
            except SpendCapExceededError as exc:
                summary.spend_cap_triggered = True
                summary.failed_count += 1
                msg = self.config.redact(str(exc))
                summary.errors.append({"question_id": str(question.question_id), "error": msg})
                self.audit.log("spend_cap_triggered", question_id=question.question_id, error=msg)
                break
            except Exception as exc:
                summary.failed_count += 1
                msg = self.config.redact(f"{type(exc).__name__}: {exc}")
                summary.errors.append({"question_id": str(question.question_id), "error": msg})
                self.audit.log("question_error", question_id=question.question_id, error=msg)

        summary.comments_pending_count = len(self.state.pending_comments())
        summary.total_cost_usd = round(self.spend_guard.spent_usd, 6)
        summary.finished_at = _utc_now_iso()
        self.state.record_run(summary.to_dict())
        self.audit.log(
            "run_finish",
            fetched_count=summary.fetched_count,
            forecasted_count=summary.forecasted_count,
            submitted_count=summary.submitted_count,
            skipped_count=summary.skipped_count,
            failed_count=summary.failed_count,
            comments_posted_count=summary.comments_posted_count,
            comments_recovered_count=summary.comments_recovered_count,
            comments_failed_count=summary.comments_failed_count,
            comments_pending_count=summary.comments_pending_count,
            total_cost_usd=summary.total_cost_usd,
            spend_cap_triggered=summary.spend_cap_triggered,
        )
        return summary
