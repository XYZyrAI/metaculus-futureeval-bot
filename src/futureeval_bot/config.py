"""Environment-driven configuration with strict offline, spend-cap, and redaction guards."""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Mapping
from urllib.parse import urlsplit

PLACEHOLDER_VALUES: frozenset[str] = frozenset(
    {
        "",
        "1234567890",
        "REPLACE_ME",
        "your-token-here",
        "your-api-key-here",
        "changeme",
        "TODO",
    }
)

# Verified tournament IDs/slugs from live Metaculus/metac-bot-template (Dec 2026)
KNOWN_TOURNAMENTS: dict[str, str | int] = {
    "minibench": "minibench",
    "minibench-active": 33234,
    "bot-testing-area": "bot-testing-area",
    "bot-testing-area-id": 32977,
    "spring-futureeval-2027": 33232,
    "fall-futureeval-2026": 33121,
    "summer-futureeval-2026": 33022,
    "spring-aib-2026": "spring-aib-2026",
    "fall-aib-2025": "fall-aib-2025",
}


class OfflineModeError(RuntimeError):
    """Raised whenever outbound HTTP is attempted while OFFLINE_MODE is enabled."""


class SpendCapExceededError(RuntimeError):
    """Raised before an LLM/API call would exceed MAX_SPEND_USD_PER_RUN."""


class MetaculusOriginError(ValueError):
    """Raised instead of sending METACULUS_TOKEN to anything but https://*.metaculus.com."""


_METACULUS_HOST_RE = re.compile(r"(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)*metaculus\.com")


def assert_metaculus_origin(url: str) -> None:
    """Allow only `https://metaculus.com` / `https://*.metaculus.com` (port 443, no userinfo).

    The offending URL is deliberately left out of the error: it may embed credentials.
    """
    raw = str(url)
    if any(ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in raw) or "\\" in raw:
        raise MetaculusOriginError("Refusing to send METACULUS_TOKEN: malformed URL")
    try:
        parts = urlsplit(raw)
        host, port = (parts.hostname or "").lower(), parts.port
    except ValueError:
        raise MetaculusOriginError("Refusing to send METACULUS_TOKEN: malformed URL") from None
    if parts.scheme.lower() != "https":
        raise MetaculusOriginError("Refusing to send METACULUS_TOKEN: URL scheme is not https")
    if "@" in parts.netloc:
        raise MetaculusOriginError("Refusing to send METACULUS_TOKEN: URL contains userinfo")
    if port not in (None, 443) or not _METACULUS_HOST_RE.fullmatch(host):
        raise MetaculusOriginError(
            f"Refusing to send METACULUS_TOKEN: host {host!r} is not the official metaculus.com origin"
        )


class DailyBudgetExceededError(SpendCapExceededError):
    """Raised before a paid LLM call would exceed MAX_SPEND_USD_PER_DAY."""


AUTO_TOURNAMENT_ALIASES: frozenset[str] = frozenset({"auto", "spring-2027-auto"})
DEFAULT_TOURNAMENT_SWITCHOVER_UTC: str = "2027-01-25T00:00:00Z"
VALID_CALIBRATION_PROFILES: frozenset[str] = frozenset({"legacy", "spring_2027"})


def parse_utc_timestamp(value: str) -> datetime:
    """Parse an explicit-timezone ISO-8601 timestamp into UTC datetime, or raise ValueError."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("UTC timestamp must be a non-empty ISO-8601 string")
    raw = value.strip()
    iso = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
    dt = datetime.fromisoformat(iso)
    if dt.tzinfo is None:
        raise ValueError(f"Timestamp {value!r} must include an explicit timezone (e.g. 'Z' or '+00:00')")
    return dt.astimezone(timezone.utc)


def _parse_optional_float(
    value: str | None,
    default: float | None,
    minimum: float = 0.0,
) -> float | None:
    if value is None or value.strip() == "":
        return default
    parsed = float(value.strip())
    if not math.isfinite(parsed) or parsed < minimum:
        raise ValueError(f"Expected finite number >= {minimum}, got {value!r}")
    return parsed


def _parse_bool(value: str | None, default: bool) -> bool:
    if value is None or value.strip() == "":
        return default
    lowered = value.strip().lower()
    if lowered in ("1", "true", "yes", "on"):
        return True
    if lowered in ("0", "false", "no", "off"):
        return False
    return default


def _parse_int(value: str | None, default: int, minimum: int = 0) -> int:
    if value is None or value.strip() == "":
        return default
    try:
        parsed = int(value.strip())
    except ValueError:
        return default
    return max(minimum, parsed)


def _parse_float(value: str | None, default: float, minimum: float = 0.0) -> float:
    if value is None or value.strip() == "":
        return default
    try:
        parsed = float(value.strip())
    except ValueError:
        return default
    return max(minimum, parsed)


def _clean_secret(value: str | None) -> str:
    if value is None:
        return ""
    stripped = value.strip()
    if stripped in PLACEHOLDER_VALUES:
        return ""
    return stripped


def load_dotenv_file(path: str | Path = ".env") -> dict[str, str]:
    """Minimal stdlib `.env` loader (does not overwrite already-set env vars)."""
    env_path = Path(path)
    loaded: dict[str, str] = {}
    if not env_path.is_file():
        return loaded
    for raw_line in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        if key and key not in os.environ:
            os.environ[key] = val
            loaded[key] = val
    return loaded


_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)(authorization[\"']?\s*[:=]\s*[\"']?(?:bearer|token)\s+)([^\s\"',;]+)"),
    re.compile(r"(?i)(token\s+)([A-Za-z0-9._\-]{12,})"),
    re.compile(r"\bsk-(?:or-v1-|ant-|proj-)?[A-Za-z0-9_\-]{12,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_\-]{20,}\b"),
    re.compile(r"\btvly-[A-Za-z0-9_\-]{12,}\b"),
)


def redact_secrets(text: str, extra_secrets: Iterable[str] = ()) -> str:
    """Redact API keys, auth headers, and supplied secret strings from logs."""
    if not text:
        return ""
    redacted = text
    for secret in extra_secrets:
        if secret and len(secret) >= 6:
            redacted = redacted.replace(secret, "[REDACTED]")
    redacted = _SECRET_PATTERNS[0].sub(r"\1[REDACTED]", redacted)
    redacted = _SECRET_PATTERNS[1].sub(r"\1[REDACTED]", redacted)
    for pattern in _SECRET_PATTERNS[2:]:
        redacted = pattern.sub("[REDACTED]", redacted)
    return redacted


@dataclass
class BotConfig:
    """Runtime configuration for FutureEval bot."""

    # Safety gates
    offline_mode: bool = True
    dry_run: bool = True
    enable_live_submit: bool = False

    # Metaculus API
    metaculus_token: str = ""
    metaculus_api_base_url: str = "https://www.metaculus.com/api"
    tournament_id: str = "bot-testing-area"
    bot_user_agent: str = "XYZyrAI-FutureEvalBot/0.1 (+https://github.com/XYZyrAI/metaculus-futureeval-bot)"

    # LLM provider credentials (never logged)
    openrouter_api_key: str = ""
    openai_api_key: str = ""
    anthropic_api_key: str = ""
    gemini_api_key: str = ""
    llm_proxy_base_url: str = ""
    llm_proxy_api_key: str = ""
    ensemble_models: tuple[str, ...] = ()
    ensemble_mode: str = "ensemble"  # "ensemble" (all slots) or "fallback" (1st success stops)
    free_model_max_retries: int = 1

    # News & research
    asknews_api_key: str = field(default="", repr=False)
    asknews_client_id: str = field(default="", repr=False)
    asknews_secret: str = field(default="", repr=False)
    asknews_token_url: str = "https://auth.asknews.app/oauth2/token"
    exa_api_key: str = field(default="", repr=False)
    tavily_api_key: str = field(default="", repr=False)
    enable_free_news_fallback: bool = True
    max_news_articles: int = 8
    news_lookback_days: int = 30

    # Calibration & automated tournament switchover (Spring 2027)
    calibration_profile: str = "legacy"
    auto_switchover_enabled: bool = False
    tournament_switchover_utc: str = DEFAULT_TOURNAMENT_SWITCHOVER_UTC
    pre_switchover_tournament_id: str = "33234"
    post_switchover_tournament_id: str = "33232"
    tournament_explicit: bool = False

    # Execution & guardrails
    enable_post_comment: bool = True
    comment_is_private: bool = True
    skip_already_forecasted: bool = True
    reforecast_hours: float = 168.0
    min_update_delta_binary: float = 0.025
    min_update_delta_mc: float = 0.04
    min_update_delta_cdf: float = 0.03
    max_questions_per_run: int = 25
    max_spend_usd_per_run: float = 0.50
    max_spend_usd_per_day: float | None = None
    http_timeout_seconds: float = 30.0
    max_retries: int = 3
    retry_base_delay_seconds: float = 1.0

    # Persistence
    state_file: str = "state/bot_state.json"
    audit_log_file: str = "logs/audit.jsonl"
    log_level: str = "INFO"

    # Extra metadata
    configured_secrets: tuple[str, ...] = field(default=(), repr=False)

    def __post_init__(self) -> None:
        parse_utc_timestamp(self.tournament_switchover_utc)
        prof = (self.calibration_profile or "legacy").strip().lower()
        if prof not in VALID_CALIBRATION_PROFILES:
            raise ValueError(
                f"Invalid calibration_profile {self.calibration_profile!r}; "
                f"expected one of {sorted(VALID_CALIBRATION_PROFILES)}"
            )
        self.calibration_profile = prof
        if self.max_spend_usd_per_day is not None:
            if isinstance(self.max_spend_usd_per_day, bool) or not math.isfinite(
                float(self.max_spend_usd_per_day)
            ):
                raise ValueError(f"max_spend_usd_per_day must be finite, got {self.max_spend_usd_per_day!r}")
            if float(self.max_spend_usd_per_day) < 0.0:
                raise ValueError("max_spend_usd_per_day cannot be negative")
            self.max_spend_usd_per_day = float(self.max_spend_usd_per_day)

    def resolve_tournament_id(self, now: datetime | None = None) -> str:
        """Resolve active tournament ID with date-driven MiniBench -> Spring 2027 switchover."""
        ref = now or datetime.now(timezone.utc)
        if ref.tzinfo is None:
            ref = ref.replace(tzinfo=timezone.utc)
        else:
            ref = ref.astimezone(timezone.utc)
        tid = str(self.tournament_id).strip()
        switchover_dt = parse_utc_timestamp(self.tournament_switchover_utc)
        if tid.lower() in AUTO_TOURNAMENT_ALIASES:
            return (
                str(self.post_switchover_tournament_id)
                if ref >= switchover_dt
                else str(self.pre_switchover_tournament_id)
            )
        if self.tournament_explicit:
            return tid
        if self.auto_switchover_enabled:
            return (
                str(self.post_switchover_tournament_id)
                if ref >= switchover_dt
                else str(self.pre_switchover_tournament_id)
            )
        return tid

    @property
    def will_publish(self) -> bool:
        """True only when offline=False, dry_run=False, and live submit explicitly enabled."""
        return (not self.offline_mode) and (not self.dry_run) and self.enable_live_submit

    @property
    def all_secret_values(self) -> tuple[str, ...]:
        raw = [
            self.metaculus_token,
            self.openrouter_api_key,
            self.openai_api_key,
            self.anthropic_api_key,
            self.gemini_api_key,
            self.llm_proxy_api_key,
            self.asknews_api_key,
            self.asknews_client_id,
            self.asknews_secret,
            self.exa_api_key,
            self.tavily_api_key,
            *self.configured_secrets,
        ]
        return tuple(s for s in raw if s and len(s) >= 6)

    def redact(self, text: str) -> str:
        return redact_secrets(text, self.all_secret_values)

    def assert_online_allowed(self, target_url: str = "") -> None:
        if self.offline_mode:
            label = f" to {target_url}" if target_url else ""
            raise OfflineModeError(
                f"Blocked outbound HTTP request{label}: OFFLINE_MODE is enabled."
            )

    def to_safe_dict(self) -> dict[str, object]:
        """Serialize configuration with secrets masked to booleans only."""
        return {
            "offline_mode": self.offline_mode,
            "dry_run": self.dry_run,
            "enable_live_submit": self.enable_live_submit,
            "will_publish": self.will_publish,
            "metaculus_api_base_url": self.metaculus_api_base_url,
            "tournament_id": self.tournament_id,
            "bot_user_agent": self.bot_user_agent,
            "has_metaculus_token": bool(self.metaculus_token),
            "has_openrouter_key": bool(self.openrouter_api_key),
            "has_openai_key": bool(self.openai_api_key),
            "has_anthropic_key": bool(self.anthropic_api_key),
            "has_gemini_key": bool(self.gemini_api_key),
            "has_llm_proxy": bool(self.llm_proxy_base_url),
            "has_asknews": bool(self.asknews_api_key or (self.asknews_client_id and self.asknews_secret)),
            "asknews_auth_mode": (
                "api_key"
                if self.asknews_api_key
                else "oauth2"
                if (self.asknews_client_id and self.asknews_secret)
                else "partial_missing"
                if (self.asknews_client_id or self.asknews_secret)
                else "none"
            ),
            "has_exa_key": bool(self.exa_api_key),
            "has_tavily_key": bool(self.tavily_api_key),
            "enable_free_news_fallback": self.enable_free_news_fallback,
            "calibration_profile": self.calibration_profile,
            "auto_switchover_enabled": self.auto_switchover_enabled,
            "tournament_switchover_utc": self.tournament_switchover_utc,
            "pre_switchover_tournament_id": self.pre_switchover_tournament_id,
            "post_switchover_tournament_id": self.post_switchover_tournament_id,
            "tournament_explicit": self.tournament_explicit,
            "ensemble_mode": self.ensemble_mode,
            "free_model_max_retries": self.free_model_max_retries,
            "max_questions_per_run": self.max_questions_per_run,
            "max_spend_usd_per_run": self.max_spend_usd_per_run,
            "max_spend_usd_per_day": self.max_spend_usd_per_day,
            "skip_already_forecasted": self.skip_already_forecasted,
            "reforecast_hours": self.reforecast_hours,
            "enable_post_comment": self.enable_post_comment,
            "comment_is_private": self.comment_is_private,
            "state_file": self.state_file,
            "audit_log_file": self.audit_log_file,
        }

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
        load_dotenv: bool = False,
        dotenv_path: str | Path = ".env",
    ) -> "BotConfig":
        if load_dotenv and env is None:
            load_dotenv_file(dotenv_path)
        src = os.environ if env is None else env
        models_raw = src.get("ENSEMBLE_MODELS", "")
        ensemble_models = tuple(m.strip() for m in models_raw.split(",") if m.strip())
        raw_mode = src.get("ENSEMBLE_MODE", "ensemble").strip().lower()
        ensemble_mode = raw_mode if raw_mode in ("ensemble", "fallback") else "ensemble"

        return cls(
            offline_mode=_parse_bool(src.get("OFFLINE_MODE"), default=True),
            dry_run=_parse_bool(src.get("DRY_RUN"), default=True),
            enable_live_submit=_parse_bool(src.get("ENABLE_LIVE_SUBMIT"), default=False),
            metaculus_token=_clean_secret(src.get("METACULUS_TOKEN")),
            metaculus_api_base_url=(
                src.get("METACULUS_API_BASE_URL", "https://www.metaculus.com/api").strip().rstrip("/")
                or "https://www.metaculus.com/api"
            ),
            tournament_id=src.get("TOURNAMENT_ID", "bot-testing-area").strip() or "bot-testing-area",
            bot_user_agent=(
                src.get("BOT_USER_AGENT", "").strip()
                or "XYZyrAI-FutureEvalBot/0.1 (+https://github.com/XYZyrAI/metaculus-futureeval-bot)"
            ),
            openrouter_api_key=_clean_secret(src.get("OPENROUTER_API_KEY")),
            openai_api_key=_clean_secret(src.get("OPENAI_API_KEY")),
            anthropic_api_key=_clean_secret(src.get("ANTHROPIC_API_KEY")),
            gemini_api_key=_clean_secret(src.get("GEMINI_API_KEY")),
            llm_proxy_base_url=src.get("LLM_PROXY_BASE_URL", "").strip().rstrip("/"),
            llm_proxy_api_key=_clean_secret(src.get("LLM_PROXY_API_KEY")),
            ensemble_models=ensemble_models,
            ensemble_mode=ensemble_mode,
            free_model_max_retries=_parse_int(src.get("FREE_MODEL_MAX_RETRIES"), default=1, minimum=0),
            asknews_api_key=_clean_secret(src.get("ASKNEWS_API_KEY")),
            asknews_client_id=_clean_secret(src.get("ASKNEWS_CLIENT_ID")),
            asknews_secret=_clean_secret(src.get("ASKNEWS_SECRET")),
            asknews_token_url=(
                src.get("ASKNEWS_TOKEN_URL", "").strip()
                or "https://auth.asknews.app/oauth2/token"
            ),
            exa_api_key=_clean_secret(src.get("EXA_API_KEY")),
            tavily_api_key=_clean_secret(src.get("TAVILY_API_KEY")),
            enable_free_news_fallback=_parse_bool(src.get("ENABLE_FREE_NEWS_FALLBACK"), default=True),
            max_news_articles=_parse_int(src.get("MAX_NEWS_ARTICLES"), default=8, minimum=1),
            news_lookback_days=_parse_int(src.get("NEWS_LOOKBACK_DAYS"), default=30, minimum=1),
            calibration_profile=(src.get("CALIBRATION_PROFILE", "").strip().lower() or "legacy"),
            auto_switchover_enabled=_parse_bool(src.get("AUTO_SWITCHOVER_ENABLED"), default=False),
            tournament_switchover_utc=(
                src.get("TOURNAMENT_SWITCHOVER_UTC", "").strip()
                or DEFAULT_TOURNAMENT_SWITCHOVER_UTC
            ),
            pre_switchover_tournament_id=(
                src.get("PRE_SWITCHOVER_TOURNAMENT_ID", "").strip() or "33234"
            ),
            post_switchover_tournament_id=(
                src.get("POST_SWITCHOVER_TOURNAMENT_ID", "").strip() or "33232"
            ),
            enable_post_comment=_parse_bool(src.get("ENABLE_POST_COMMENT"), default=True),
            comment_is_private=_parse_bool(src.get("COMMENT_IS_PRIVATE"), default=True),
            skip_already_forecasted=_parse_bool(src.get("SKIP_ALREADY_FORECASTED"), default=True),
            reforecast_hours=_parse_float(src.get("REFORECAST_HOURS"), default=168.0, minimum=0.0),
            min_update_delta_binary=_parse_float(src.get("MIN_UPDATE_DELTA_BINARY"), default=0.025, minimum=0.0),
            min_update_delta_mc=_parse_float(src.get("MIN_UPDATE_DELTA_MC"), default=0.04, minimum=0.0),
            min_update_delta_cdf=_parse_float(src.get("MIN_UPDATE_DELTA_CDF"), default=0.03, minimum=0.0),
            max_questions_per_run=_parse_int(src.get("MAX_QUESTIONS_PER_RUN"), default=25, minimum=1),
            max_spend_usd_per_run=_parse_float(src.get("MAX_SPEND_USD_PER_RUN"), default=0.50, minimum=0.0),
            max_spend_usd_per_day=_parse_optional_float(src.get("MAX_SPEND_USD_PER_DAY"), default=None, minimum=0.0),
            http_timeout_seconds=_parse_float(src.get("HTTP_TIMEOUT_SECONDS"), default=30.0, minimum=1.0),
            max_retries=_parse_int(src.get("MAX_RETRIES"), default=3, minimum=0),
            retry_base_delay_seconds=_parse_float(src.get("RETRY_BASE_DELAY_SECONDS"), default=1.0, minimum=0.0),
            state_file=src.get("STATE_FILE", "state/bot_state.json").strip() or "state/bot_state.json",
            audit_log_file=src.get("AUDIT_LOG_FILE", "logs/audit.jsonl").strip() or "logs/audit.jsonl",
            log_level=src.get("LOG_LEVEL", "INFO").strip().upper() or "INFO",
        )
