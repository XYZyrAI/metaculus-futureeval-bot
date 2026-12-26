"""Atomic disk-backed bot state store and secret-redacted JSONL audit logger."""

from __future__ import annotations

import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from .config import redact_secrets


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
        self._data: dict[str, Any] = self._load()

    def _load(self) -> dict[str, Any]:
        for candidate in (self.path, self.path.with_suffix(self.path.suffix + ".bak")):
            if not candidate.is_file():
                continue
            try:
                raw = json.loads(candidate.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    raw.setdefault("forecasts", {})
                    raw.setdefault("runs", [])
                    return raw
            except (OSError, json.JSONDecodeError):
                continue
        return {"version": 1, "forecasts": {}, "runs": []}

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
    ) -> None:
        self._data.setdefault("forecasts", {})[str(question_id)] = {
            "question_id": question_id,
            "post_id": post_id,
            "question_type": question_type,
            "summary_value": summary_value,
            "submitted": submitted,
            "tournament_id": str(tournament_id) if tournament_id is not None else "",
            "updated_at": _utc_now_iso(),
        }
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
                "total_cost_usd": summary_dict.get("total_cost_usd"),
            }
        )
        if len(runs) > max_history:
            self._data["runs"] = runs[-max_history:]
        self.save()

    def save(self) -> None:
        _atomic_write_json(self.path, self._data)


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
