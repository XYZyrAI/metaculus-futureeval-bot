"""Atomic disk-backed bot state store and secret-redacted JSONL audit logger."""

from __future__ import annotations

import json
import math
import os
import shutil
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from .config import DailyBudgetExceededError, redact_secrets


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    bak_path = path.with_suffix(path.suffix + ".bak")
    payload = json.dumps(data, indent=2, sort_keys=True) + "\n"
    if path.is_file():
        try:
            shutil.copy2(path, bak_path)
        except OSError:
            pass
    tmp_path.write_text(payload, encoding="utf-8")
    os.replace(tmp_path, path)


class StateStore:
    """Persistent atomic JSON state tracking forecasted questions and latest values."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self._corrupt_primary: bool = False
        self._data: dict[str, Any] = self._load()

    def _load(self) -> dict[str, Any]:
        primary_corrupt = False
        for idx, candidate in enumerate((self.path, self.path.with_suffix(self.path.suffix + ".bak"))):
            if not candidate.is_file():
                continue
            try:
                raw = json.loads(candidate.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    raw.setdefault("forecasts", {})
                    raw.setdefault("runs", [])
                    raw.setdefault("daily_spend_usd", {})
                    raw.setdefault("spend_reservations", {})
                    if idx > 0 and primary_corrupt:
                        self._corrupt_primary = True
                    return raw
                if idx == 0:
                    primary_corrupt = True
            except (OSError, json.JSONDecodeError):
                if idx == 0:
                    primary_corrupt = True
                continue
        if primary_corrupt:
            self._corrupt_primary = True
        return {
            "version": 1,
            "forecasts": {},
            "runs": [],
            "daily_spend_usd": {},
            "spend_reservations": {},
        }

    def get_last_forecast(self, question_id: int) -> dict[str, Any] | None:
        return self._data.get("forecasts", {}).get(str(question_id))

    def has_forecasted(self, question_id: int) -> bool:
        return str(question_id) in self._data.get("forecasts", {})

    def record_forecast(
        self,
        question_id: int,
        post_id: int,
        question_type: str,
        summary_value: Any,
        submitted: bool,
        tournament_id: str | int | None = None,
        pending_comment: str | None = None,
    ) -> None:
        """Record a forecast. `pending_comment` queues its mandatory comment until delivered."""
        forecasts = self._data.setdefault("forecasts", {})
        previous = forecasts.get(str(question_id)) or {}
        if not submitted and previous.get("comment_posted") is False:
            return  # a dry run must not erase a live forecast's undelivered comment
        forecasts[str(question_id)] = {
            "question_id": question_id,
            "post_id": post_id,
            "question_type": question_type,
            "summary_value": summary_value,
            "submitted": submitted,
            "tournament_id": str(tournament_id) if tournament_id is not None else "",
            "updated_at": _utc_now_iso(),
            # False = owed and queued; True = delivered; None = not applicable
            "comment_posted": False if pending_comment is not None else None,
            "pending_comment": pending_comment,
            "comment_attempts": 0,
            "comment_last_error": None,
        }
        if submitted:
            self._data.get("submission_intents", {}).pop(str(question_id), None)
        self.save()

    def pending_comments(self) -> list[dict[str, Any]]:
        """Submitted forecasts whose comment is still owed, least-attempted first."""
        owed = [
            dict(rec)
            for rec in self._data.get("forecasts", {}).values()
            if rec.get("submitted") and rec.get("comment_posted") is False and rec.get("pending_comment")
        ]
        return sorted(owed, key=lambda rec: (rec.get("comment_attempts") or 0, rec["question_id"]))

    def mark_comment(self, question_id: int, *, posted: bool, error: str = "") -> None:
        """Record the outcome of one delivery attempt."""
        rec = self._data["forecasts"][str(question_id)]
        rec["comment_attempts"] = int(rec.get("comment_attempts") or 0) + 1
        rec["comment_posted"] = posted
        rec["comment_last_error"] = None if posted else error
        if posted:
            rec["pending_comment"] = None
        self.save()

    # A forecast POST can time out after the server accepted it, or the process can die before
    # the result is stored. The intent, saved first, keeps the comment text for that case.

    def record_submission_intent(self, question_id: int, **record_fields: Any) -> None:
        self._data.setdefault("submission_intents", {})[str(question_id)] = {
            "question_id": question_id,
            "created_at": _utc_now_iso(),
            **record_fields,
        }
        self.save()

    def submission_intents(self) -> list[dict[str, Any]]:
        return [dict(x) for x in self._data.get("submission_intents", {}).values()]

    def discard_submission_intent(self, question_id: int) -> None:
        if self._data.get("submission_intents", {}).pop(str(question_id), None) is not None:
            self.save()

    def record_run(self, summary_dict: dict[str, Any], max_history: int = 100) -> None:
        runs = self._data.setdefault("runs", [])
        runs.append(
            {
                "started_at": summary_dict.get("started_at"),
                "finished_at": summary_dict.get("finished_at"),
                "tournament_id": summary_dict.get("tournament_id"),
                "offline_mode": summary_dict.get("offline_mode"),
                "dry_run": summary_dict.get("dry_run"),
                "fetched_count": summary_dict.get("fetched_count"),
                "forecasted_count": summary_dict.get("forecasted_count"),
                "submitted_count": summary_dict.get("submitted_count"),
                "skipped_count": summary_dict.get("skipped_count"),
                "failed_count": summary_dict.get("failed_count"),
                "comments_posted_count": summary_dict.get("comments_posted_count"),
                "comments_recovered_count": summary_dict.get("comments_recovered_count"),
                "comments_failed_count": summary_dict.get("comments_failed_count"),
                "comments_pending_count": summary_dict.get("comments_pending_count"),
                "total_cost_usd": summary_dict.get("total_cost_usd"),
            }
        )
        if len(runs) > max_history:
            self._data["runs"] = runs[-max_history:]
        self.save()

    def save(self) -> None:
        _atomic_write_json(self.path, self._data)

    @staticmethod
    def _validate_usd(amount: float, label: str) -> float:
        if isinstance(amount, bool):
            raise ValueError(f"{label} cannot be boolean")
        val = float(amount)
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"{label} must be finite and >= 0, got {amount!r}")
        return math.ceil(val * 1_000_000.0) / 1_000_000.0

    def daily_committed_spend(self, day: str) -> float:
        """Return settled USD spend recorded for UTC day `YYYY-MM-DD`."""
        with self._lock:
            ledger = self._data.setdefault("daily_spend_usd", {})
            return float(ledger.get(day, 0.0))

    def daily_spend(self, day: str) -> float:
        """Return settled plus active in-flight reserved USD spend for UTC day `YYYY-MM-DD`."""
        with self._lock:
            ledger = self._data.setdefault("daily_spend_usd", {})
            reservations = self._data.setdefault("spend_reservations", {})
            committed = float(ledger.get(day, 0.0))
            reserved = sum(
                float(rec.get("usd", 0.0))
                for rec in reservations.values()
                if isinstance(rec, dict) and rec.get("day") == day
            )
            return round(committed + reserved, 6)

    def reserve_daily_spend(self, usd: float, *, cap: float, day: str) -> str:
        """Atomically check and persist a daily spend reservation BEFORE any paid HTTP call."""
        req = self._validate_usd(usd, "usd")
        cap_val = self._validate_usd(cap, "cap")
        with self._lock:
            if self._corrupt_primary:
                raise DailyBudgetExceededError(
                    f"State file integrity check failed; refusing paid LLM call on UTC day {day}"
                )
            ledger = self._data.setdefault("daily_spend_usd", {})
            reservations = self._data.setdefault("spend_reservations", {})
            committed = float(ledger.get(day, 0.0))
            reserved = sum(
                float(rec.get("usd", 0.0))
                for rec in reservations.values()
                if isinstance(rec, dict) and rec.get("day") == day
            )
            projected = committed + reserved + req
            if projected > cap_val + 1e-12:
                raise DailyBudgetExceededError(
                    f"Daily LLM budget exceeded for {day}: projected ${projected:.6f} > cap ${cap_val:.6f}"
                )
            res_id = uuid.uuid4().hex
            reservations[res_id] = {"day": day, "usd": req, "created_at": _utc_now_iso()}
            self.save()
            return res_id

    def settle_daily_spend(self, reservation_id: str, actual_usd: float) -> None:
        """Convert an in-flight reservation into settled spend on the reservation's UTC day."""
        actual = self._validate_usd(actual_usd, "actual_usd")
        with self._lock:
            reservations = self._data.setdefault("spend_reservations", {})
            rec = reservations.pop(reservation_id, None)
            if rec is None:
                return
            day = str(rec.get("day") or datetime.now(timezone.utc).strftime("%Y-%m-%d"))
            ledger = self._data.setdefault("daily_spend_usd", {})
            prev = float(ledger.get(day, 0.0))
            ledger[day] = math.ceil((prev + actual) * 1_000_000.0) / 1_000_000.0
            self.save()

    def release_daily_spend(self, reservation_id: str) -> None:
        """Release an unbilled reservation (e.g., HTTP 400/401/403/404/429)."""
        with self._lock:
            reservations = self._data.setdefault("spend_reservations", {})
            if reservations.pop(reservation_id, None) is not None:
                self.save()


class AuditLogger:
    """Append-only JSONL audit logger that redacts all tokens/API keys before write."""

    def __init__(self, path: str | Path, secrets: Iterable[str] = ()) -> None:
        self.path = Path(path)
        self._secrets = tuple(s for s in secrets if s and len(s) >= 6)

    def _scrub(self, obj: Any) -> Any:
        if isinstance(obj, str):
            return redact_secrets(obj, self._secrets)
        if isinstance(obj, dict):
            return {k: self._scrub(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [self._scrub(v) for v in obj]
        return obj

    def log(self, event: str, **fields: Any) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        entry = {"ts": _utc_now_iso(), "event": event, **self._scrub(fields)}
        line = json.dumps(entry, sort_keys=True) + "\n"
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(line)
