"""Live news & base-rate retrieval chain with zero-cost public fallbacks and cutoff guard."""

from __future__ import annotations

import base64
import json
import math
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import Callable, Protocol, Sequence

from .config import BotConfig
from .models import NewsArticle, Question

_ALLOWED_ACRONYMS: frozenset[str] = frozenset(
    {"US", "UK", "AI", "EU", "UN", "G7", "G20", "Q1", "Q2", "Q3", "Q4", "S&P"}
)
_NEGATION_TOKENS: frozenset[str] = frozenset(
    {
        "not", "no", "never", "without", "wont", "cannot", "cant", "dont",
        "doesnt", "didnt", "reject", "rejected", "deny", "denied", "fails",
        "failed", "halts", "halted", "cancel", "canceled", "cancelled",
    }
)
_TRACKING_QUERY_PARAMS: frozenset[str] = frozenset(
    {"gclid", "fbclid", "mc_cid", "mc_eid", "ref", "ref_src", "igshid"}
)
_STRUCTURED_NUM_RE = re.compile(
    r"(?:\$\d[\d,]*(?:\.\d+)?(?:\s?(?:bn|mn|[kKmMbBtT]\b))?)"
    r"|(?:\d[\d,]*(?:\.\d+)?\s?(?:%|bps\b|bn\b|[kKmMbB]\b))"
)
_BARE_YEAR_RE = re.compile(r"^(?:19|20)\d{2}$")
_STOPWORDS = frozenset(
    {
        "will", "the", "this", "that", "from", "with", "have", "been", "before", "after",
        "during", "between", "about", "what", "when", "where", "which", "whose", "their",
        "there", "than", "then", "into", "over", "under", "more", "less", "least", "most",
        "many", "much", "does", "would", "could", "should", "total", "number", "percent",
        "percentage", "average", "metaculus", "question", "resolve", "according", "end",
        "year", "month", "week", "date", "time", "2024", "2025", "2026", "2027", "2028",
    }
)


class AskNewsAuthError(RuntimeError):
    """Raised on AskNews OAuth2/API authentication failure without leaking tokens or secrets."""


def parse_timestamp(value: str | None) -> datetime | None:
    """Parse ISO-8601, RFC-2822, or GDELT `YYYYMMDDHHMMSS` timestamps into UTC datetime."""
    if not value:
        return None
    s = str(value).strip()
    if not s:
        return None
    # GDELT compact format e.g. 20261226T153000Z or 20261226153000
    if re.fullmatch(r"\d{8}T?\d{6}Z?", s):
        digits = s.replace("T", "").replace("Z", "")
        try:
            return datetime.strptime(digits, "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
        except ValueError:
            pass
    try:
        iso = s[:-1] + "+00:00" if s.endswith("Z") else s
        dt = datetime.fromisoformat(iso)
        return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(s)
        return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except (TypeError, ValueError):
        return None


def build_search_query(question: Question, max_terms: int = 8) -> str:
    """Extract high-signal entities, acronyms (US/UK/AI/G7/Q1-Q4), and numeric terms."""
    title = re.sub(r"\bU\.S\.(?:A\.)?", "US", question.title)
    title = re.sub(r"\bU\.K\.", "UK", title)

    candidates: list[tuple[int, int, str]] = []  # (char_pos, priority_0_high, token)
    seen: set[str] = set()
    used_spans: list[tuple[int, int]] = []

    def _overlaps(s: int, e: int) -> bool:
        return any(not (e <= us or s >= ue) for us, ue in used_spans)

    # 1. Structured numbers (e.g., 3%, 4.5%, $50, 25 bps, $2.4B)
    for m in _STRUCTURED_NUM_RE.finditer(title):
        raw = re.sub(r"\s+", " ", m.group(0)).strip()
        key = raw.lower()
        if key not in seen and not _BARE_YEAR_RE.fullmatch(raw):
            seen.add(key)
            used_spans.append((m.start(), m.end()))
            candidates.append((m.start(), 0, raw))

    # 2. Explicit case-sensitive acronyms (S&P, US, UK, AI, EU, UN, G7, G20, Q1-Q4)
    for m in re.finditer(r"S&P|\b[A-Z][A-Z0-9]{1,2}\b", title):
        if _overlaps(m.start(), m.end()):
            continue
        tok = m.group(0)
        if tok in _ALLOWED_ACRONYMS:
            key = tok.lower()
            if key not in seen:
                seen.add(key)
                used_spans.append((m.start(), m.end()))
                candidates.append((m.start(), 0, tok))

    # 3. Standard keywords (len >= 3, excluding stopwords and bare years)
    for m in re.finditer(r"[A-Za-z0-9][A-Za-z0-9.\-%$]*", title):
        if _overlaps(m.start(), m.end()):
            continue
        raw = m.group(0).strip(".,-:")
        low = raw.lower()
        if len(low) < 3 or low in _STOPWORDS or _BARE_YEAR_RE.fullmatch(low) or low in seen:
            continue
        seen.add(low)
        candidates.append((m.start(), 1, raw))

    if not candidates:
        return question.title[:120]

    # If over max_terms, retain priority tokens first, then fill with earliest ordinary terms
    if len(candidates) > max_terms:
        pri = [c for c in candidates if c[1] == 0]
        ord_terms = [c for c in candidates if c[1] == 1]
        selected = (pri + ord_terms)[:max_terms]
    else:
        selected = candidates

    selected.sort(key=lambda item: item[0])
    return " ".join(tok for _, _, tok in selected)


def _normalize_url(url: str) -> str:
    parsed = urllib.parse.urlparse(url.strip())
    host = parsed.netloc.lower()
    if host.startswith("www."):
        host = host[4:]
    kept_params: list[tuple[str, str]] = []
    for k, v in urllib.parse.parse_qsl(parsed.query, keep_blank_values=False):
        kl = k.lower()
        if kl.startswith("utm_") or kl in _TRACKING_QUERY_PARAMS:
            continue
        kept_params.append((k, v))
    kept_params.sort()
    clean_query = urllib.parse.urlencode(kept_params)
    return urllib.parse.urlunparse(
        (parsed.scheme.lower(), host, parsed.path.rstrip("/"), "", clean_query, "")
    )


def _title_signature(title: str) -> tuple[frozenset[str], frozenset[str], frozenset[str]]:
    """Strip trailing publisher suffix and extract (tokens, number_tokens, negation_tokens)."""
    stripped = re.sub(r"\s+(?:[-|])\s+[^-|]{2,40}$", "", title.strip())
    words = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", stripped.lower())
    nums = frozenset(w for w in words if any(ch.isdigit() for ch in w))
    negs = frozenset(w for w in words if w in _NEGATION_TOKENS)
    toks = frozenset(w for w in words if len(w) >= 2 and w not in {"the", "and", "for", "with", "that", "from"})
    return toks, nums, negs


def _is_near_duplicate_title(
    sig_a: tuple[frozenset[str], frozenset[str], frozenset[str]],
    sig_b: tuple[frozenset[str], frozenset[str], frozenset[str]],
) -> bool:
    toks_a, nums_a, negs_a = sig_a
    toks_b, nums_b, negs_b = sig_b
    if not toks_a or not toks_b:
        return False
    if nums_a != nums_b or negs_a != negs_b:
        return False
    union = toks_a | toks_b
    return (len(toks_a & toks_b) / len(union)) >= 0.80


def _lexical_relevance(article: NewsArticle, query_terms: frozenset[str]) -> float:
    if not query_terms:
        return 0.0
    haystack = frozenset(re.findall(r"[a-z0-9]+", f"{article.title} {article.summary}".lower()))
    if not haystack:
        return 0.0
    return len(query_terms & haystack) / len(query_terms)


def filter_and_dedup_articles(
    articles: Sequence[NewsArticle],
    max_articles: int = 8,
    cutoff_time: str | datetime | None = None,
    lookback_days: int | None = None,
    allow_undated: bool = False,
    *,
    query: str | None = None,
    recency_half_life_days: float = 7.0,
) -> list[NewsArticle]:
    """Cutoff-filter, score (relevance + recency), sort, and deduplicate articles."""
    cutoff_dt: datetime | None = None
    if cutoff_time is not None:
        if isinstance(cutoff_time, datetime):
            cutoff_dt = cutoff_time
        else:
            cutoff_dt = parse_timestamp(cutoff_time)
            if cutoff_dt is None:
                raise ValueError(f"Unparseable cutoff_time: {cutoff_time!r}")
        if cutoff_dt.tzinfo is None:
            cutoff_dt = cutoff_dt.replace(tzinfo=timezone.utc)
        else:
            cutoff_dt = cutoff_dt.astimezone(timezone.utc)

    anchor_dt = cutoff_dt or datetime.now(timezone.utc)
    min_dt: datetime | None = None
    if lookback_days is not None and lookback_days > 0:
        min_dt = anchor_dt - timedelta(days=lookback_days)

    # 1. Strict cutoff and lookback filtering
    eligible: list[tuple[NewsArticle, datetime | None]] = []
    for art in articles:
        art_dt = parse_timestamp(art.published_at)
        if cutoff_dt is not None:
            if art_dt is None and not allow_undated:
                continue
            if art_dt is not None and art_dt > cutoff_dt:
                continue
        if min_dt is not None and art_dt is not None and art_dt < min_dt:
            continue
        eligible.append((art, art_dt))

    # 2. Score and sort BEFORE dedup so the highest-quality copy survives
    query_terms = frozenset(re.findall(r"[a-z0-9]+", (query or "").lower()))
    has_provider_scores = any(a.relevance_score > 0.0 for a, _ in eligible)
    half_life = max(0.5, float(recency_half_life_days))
    epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)

    if query_terms or has_provider_scores:
        scored: list[tuple[float, datetime, NewsArticle]] = []
        for art, art_dt in eligible:
            prov_rel = min(1.0, max(0.0, float(art.relevance_score)))
            lex_rel = _lexical_relevance(art, query_terms)
            rel = max(prov_rel, lex_rel)
            if art_dt is not None:
                age_days = max(0.0, (anchor_dt - art_dt).total_seconds() / 86400.0)
                rec = 0.5 ** (age_days / half_life)
            else:
                rec = 0.0
            composite = 0.65 * rel + 0.35 * rec
            scored.append((composite, art_dt or epoch, art))
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        ordered = [art for _, _, art in scored]
    else:
        eligible.sort(
            key=lambda pair: (pair[1] or epoch, pair[0].relevance_score),
            reverse=True,
        )
        ordered = [art for art, _ in eligible]

    # 3. Deduplicate by normalized URL and near-duplicate title (preserving numbers & negations)
    kept: list[NewsArticle] = []
    seen_urls: set[str] = set()
    seen_title_sigs: list[tuple[frozenset[str], frozenset[str], frozenset[str]]] = []
    for art in ordered:
        u_key = _normalize_url(art.url) if art.url else ""
        if u_key and u_key in seen_urls:
            continue
        t_sig = _title_signature(art.title) if art.title else (frozenset(), frozenset(), frozenset())
        if t_sig[0] and any(_is_near_duplicate_title(t_sig, prev) for prev in seen_title_sigs):
            continue
        if u_key:
            seen_urls.add(u_key)
        if t_sig[0]:
            seen_title_sigs.append(t_sig)
        kept.append(art)
        if len(kept) >= max_articles:
            break

    return kept


class NewsProvider(Protocol):
    name: str

    def search(self, query: str, max_results: int = 8) -> list[NewsArticle]:
        ...


HttpFetchFn = Callable[[str, dict[str, str], bytes | None, float], tuple[int, str]]


class _NoAuthRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse HTTP redirects when carrying Authorization headers so tokens never leak across origins."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
        if req.has_header("Authorization"):
            raise AskNewsAuthError(f"status=redirect_{code}_blocked")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _default_http_fetch(
    config: BotConfig,
    url: str,
    headers: dict[str, str],
    body: bytes | None,
    timeout: float,
) -> tuple[int, str]:
    config.assert_online_allowed(url)
    req = urllib.request.Request(url, data=body, headers=headers, method="POST" if body else "GET")
    try:
        opener = urllib.request.build_opener(_NoAuthRedirectHandler())
        with opener.open(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", errors="replace")


@dataclass
class MockNewsProvider:
    """Deterministic offline news provider keyed by question_id/title substring or default fixtures."""

    fixtures: dict[str, list[NewsArticle]]
    name: str = "mock"

    def search(self, query: str, max_results: int = 8) -> list[NewsArticle]:
        if query in self.fixtures:
            return self.fixtures[query][:max_results]
        q_low = query.lower()
        for key, items in self.fixtures.items():
            if key != "__default__" and key.lower() in q_low:
                return items[:max_results]
        return list(self.fixtures.get("__default__", []))[:max_results]


class AskNewsTokenCache:
    """Thread-safe OAuth2 client-credentials token cache for AskNews Pro."""

    def __init__(
        self,
        config: BotConfig,
        *,
        fetch_fn: HttpFetchFn | None = None,
        clock: Callable[[], float] = time.time,
        buffer_s: float = 60.0,
    ) -> None:
        self.config = config
        self._fetch = fetch_fn or (
            lambda u, h, b, t: _default_http_fetch(self.config, u, h, b, t)
        )
        self._clock = clock
        self._buffer_s = max(0.0, float(buffer_s))
        self._lock = threading.Lock()
        self._token: str = ""
        self._expires_at: float = 0.0

    def get(self, *, force_refresh: bool = False) -> str:
        """Return a valid OAuth2 access token, refreshing safely under lock when needed."""
        token_url = self.config.asknews_token_url
        self.config.assert_online_allowed(token_url)
        with self._lock:
            now = float(self._clock())
            if not force_refresh and self._token and now < self._expires_at:
                return self._token

            if not (self.config.asknews_client_id and self.config.asknews_secret):
                raise AskNewsAuthError("status=missing_oauth2_credentials")

            basic_raw = f"{self.config.asknews_client_id}:{self.config.asknews_secret}".encode("utf-8")
            basic_b64 = base64.b64encode(basic_raw).decode("ascii")
            headers = {
                "Authorization": f"Basic {basic_b64}",
                "Content-Type": "application/x-www-form-urlencoded",
                "Accept": "application/json",
                "User-Agent": self.config.bot_user_agent,
            }
            body = urllib.parse.urlencode(
                {"grant_type": "client_credentials", "scope": "news"}
            ).encode("utf-8")
            status, text = self._fetch(token_url, headers, body, self.config.http_timeout_seconds)
            if status >= 400:
                raise AskNewsAuthError(f"status={status}") from None
            try:
                data = json.loads(text)
            except json.JSONDecodeError:
                raise AskNewsAuthError("status=invalid_json") from None
            token = str(data.get("access_token") or "").strip() if isinstance(data, dict) else ""
            if not token:
                raise AskNewsAuthError("status=missing_access_token") from None

            raw_ttl = data.get("expires_in") if isinstance(data, dict) else None
            ttl: float | None = None
            if not isinstance(raw_ttl, bool) and isinstance(raw_ttl, (int, float, str)):
                try:
                    cand = float(raw_ttl)
                    if math.isfinite(cand) and cand > 0.0:
                        ttl = cand
                except ValueError:
                    ttl = None

            if ttl is not None:
                eff_buf = min(self._buffer_s, ttl * 0.1)
                self._token = token
                self._expires_at = now + max(0.0, ttl - eff_buf)
            else:
                self._token = ""
                self._expires_at = 0.0
            return token


class AskNewsProvider:
    """AskNews Pro `/v1/news/search` adapter supporting Bearer API key and OAuth2 client_credentials."""

    name = "asknews"

    def __init__(
        self,
        config: BotConfig,
        fetch_fn: HttpFetchFn | None = None,
        token_cache: AskNewsTokenCache | None = None,
    ) -> None:
        self.config = config
        self._fetch = fetch_fn or (
            lambda u, h, b, t: _default_http_fetch(self.config, u, h, b, t)
        )
        self._token_cache = token_cache or AskNewsTokenCache(config, fetch_fn=self._fetch)
        self._pending_warnings: list[str] = []

    def has_credentials(self) -> bool:
        return bool(
            self.config.asknews_api_key
            or (self.config.asknews_client_id and self.config.asknews_secret)
        )

    def partial_credentials_warning(self) -> str | None:
        if self.config.asknews_api_key:
            return None
        has_id = bool(self.config.asknews_client_id)
        has_sec = bool(self.config.asknews_secret)
        if has_id and not has_sec:
            return "asknews: ASKNEWS_CLIENT_ID is set but ASKNEWS_SECRET is missing; skipping AskNews"
        if has_sec and not has_id:
            return "asknews: ASKNEWS_SECRET is set but ASKNEWS_CLIENT_ID is missing; skipping AskNews"
        return None

    def consume_warnings(self) -> list[str]:
        out = list(self._pending_warnings)
        self._pending_warnings.clear()
        return out

    def search(self, query: str, max_results: int = 8) -> list[NewsArticle]:
        warn = self.partial_credentials_warning()
        if warn:
            self._pending_warnings.append(warn)
            return []
        if not self.has_credentials():
            return []

        params = urllib.parse.urlencode(
            {"query": query, "n_articles": max_results, "return_type": "dicts", "strategy": "latest news"}
        )
        url = f"https://api.asknews.app/v1/news/search?{params}"
        self.config.assert_online_allowed(url)

        using_oauth = not bool(self.config.asknews_api_key)
        token = self.config.asknews_api_key if not using_oauth else self._token_cache.get()

        def _call(bearer: str) -> tuple[int, str]:
            headers = {
                "Authorization": f"Bearer {bearer}",
                "Accept": "application/json",
                "User-Agent": self.config.bot_user_agent,
            }
            return self._fetch(url, headers, None, self.config.http_timeout_seconds)

        status, text = _call(token)
        if status == 401 and using_oauth:
            token = self._token_cache.get(force_refresh=True)
            status, text = _call(token)
        if status == 401:
            raise AskNewsAuthError("status=401") from None
        if status >= 400:
            raise RuntimeError(f"AskNews HTTP {status}")

        data = json.loads(text)
        items = data.get("as_dicts") or data.get("results") or []
        out: list[NewsArticle] = []
        for a in items[:max_results]:
            raw_score = a.get("score") if a.get("score") is not None else a.get("relevance")
            rel = 0.0
            if not isinstance(raw_score, bool) and isinstance(raw_score, (int, float, str)):
                try:
                    val = float(raw_score)
                    if math.isfinite(val):
                        rel = min(1.0, max(0.0, val))
                except ValueError:
                    rel = 0.0
            out.append(
                NewsArticle(
                    title=str(a.get("eng_title") or a.get("title") or ""),
                    url=str(a.get("article_url") or a.get("url") or ""),
                    summary=str(a.get("summary") or "")[:600],
                    source=str(a.get("source_id") or a.get("source") or "asknews"),
                    published_at=str(a.get("pub_date") or "") or None,
                    provider=self.name,
                    relevance_score=rel,
                )
            )
        return out


class KeenableProvider:
    """Keenable search provider (verified in upstream template: keyed 100k/mo free or public keyless)."""

    name = "keenable"

    def __init__(
        self,
        config: BotConfig,
        api_key: str = "",
        fetch_fn: HttpFetchFn | None = None,
    ) -> None:
        self.config = config
        self.api_key = api_key
        self._fetch = fetch_fn or (
            lambda u, h, b, t: _default_http_fetch(self.config, u, h, b, t)
        )

    def search(self, query: str, max_results: int = 8) -> list[NewsArticle]:
        endpoint = (
            "https://api.keenable.ai/v1/search"
            if self.api_key
            else "https://api.keenable.ai/v1/search/public"
        )
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": self.config.bot_user_agent,
            "X-Keenable-Title": "futureeval-bot",
        }
        if self.api_key:
            headers["X-API-Key"] = self.api_key
        body = json.dumps({"query": query, "num_results": max_results}).encode("utf-8")
        status, text = self._fetch(endpoint, headers, body, self.config.http_timeout_seconds)
        if status >= 400:
            raise RuntimeError(f"Keenable HTTP {status}")
        data = json.loads(text)
        items = data.get("results") or []
        return [
            NewsArticle(
                title=str(a.get("title") or ""),
                url=str(a.get("url") or ""),
                summary=str(a.get("snippet") or a.get("content") or "")[:600],
                source=str(a.get("source") or "keenable"),
                published_at=a.get("published_date") or a.get("date"),
                provider=self.name,
            )
            for a in items[:max_results]
        ]


class ExaProvider:
    """Exa `/search` API provider (optional)."""

    name = "exa"

    def __init__(self, config: BotConfig, fetch_fn: HttpFetchFn | None = None) -> None:
        self.config = config
        self._fetch = fetch_fn or (
            lambda u, h, b, t: _default_http_fetch(self.config, u, h, b, t)
        )

    def search(self, query: str, max_results: int = 8) -> list[NewsArticle]:
        if not self.config.exa_api_key:
            return []
        url = "https://api.exa.ai/search"
        headers = {
            "x-api-key": self.config.exa_api_key,
            "Content-Type": "application/json",
            "User-Agent": self.config.bot_user_agent,
        }
        body = json.dumps(
            {"query": query, "numResults": max_results, "contents": {"text": {"maxCharacters": 500}}}
        ).encode("utf-8")
        status, text = self._fetch(url, headers, body, self.config.http_timeout_seconds)
        if status >= 400:
            raise RuntimeError(f"Exa HTTP {status}")
        data = json.loads(text)
        return [
            NewsArticle(
                title=str(a.get("title") or ""),
                url=str(a.get("url") or ""),
                summary=str(a.get("text") or "")[:600],
                source=str(a.get("author") or "exa"),
                published_at=a.get("publishedDate"),
                provider=self.name,
            )
            for a in (data.get("results") or [])[:max_results]
        ]


class TavilyProvider:
    """Tavily `/search` API provider (optional)."""

    name = "tavily"

    def __init__(self, config: BotConfig, fetch_fn: HttpFetchFn | None = None) -> None:
        self.config = config
        self._fetch = fetch_fn or (
            lambda u, h, b, t: _default_http_fetch(self.config, u, h, b, t)
        )

    def search(self, query: str, max_results: int = 8) -> list[NewsArticle]:
        if not self.config.tavily_api_key:
            return []
        url = "https://api.tavily.com/search"
        headers = {
            "Content-Type": "application/json",
            "User-Agent": self.config.bot_user_agent,
        }
        body = json.dumps(
            {
                "api_key": self.config.tavily_api_key,
                "query": query,
                "max_results": max_results,
                "topic": "news",
            }
        ).encode("utf-8")
        status, text = self._fetch(url, headers, body, self.config.http_timeout_seconds)
        if status >= 400:
            raise RuntimeError(f"Tavily HTTP {status}")
        data = json.loads(text)
        return [
            NewsArticle(
                title=str(a.get("title") or ""),
                url=str(a.get("url") or ""),
                summary=str(a.get("content") or "")[:600],
                source="tavily",
                published_at=a.get("published_date"),
                provider=self.name,
                relevance_score=float(a.get("score") or 0.0),
            )
            for a in (data.get("results") or [])[:max_results]
        ]


class GoogleNewsRSSProvider:
    """$0 keyless Google News RSS fallback."""

    name = "google_news_rss"

    def __init__(self, config: BotConfig, fetch_fn: HttpFetchFn | None = None) -> None:
        self.config = config
        self._fetch = fetch_fn or (
            lambda u, h, b, t: _default_http_fetch(self.config, u, h, b, t)
        )

    def search(self, query: str, max_results: int = 8) -> list[NewsArticle]:
        q = urllib.parse.quote_plus(query)
        url = f"https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en"
        headers = {"User-Agent": self.config.bot_user_agent, "Accept": "application/rss+xml,text/xml"}
        status, xml_text = self._fetch(url, headers, None, min(15.0, self.config.http_timeout_seconds))
        if status >= 400:
            raise RuntimeError(f"Google News RSS HTTP {status}")
        root = ET.fromstring(xml_text)
        articles: list[NewsArticle] = []
        for item in root.findall(".//item")[:max_results]:
            title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            desc = re.sub(r"<[^>]+>", " ", (item.findtext("description") or "")).strip()
            pub = (item.findtext("pubDate") or "").strip() or None
            source_el = item.find("source")
            source = source_el.text.strip() if source_el is not None and source_el.text else "google_news"
            if title and link:
                articles.append(
                    NewsArticle(
                        title=title,
                        url=link,
                        summary=re.sub(r"\s+", " ", desc)[:500],
                        source=source,
                        published_at=pub,
                        provider=self.name,
                    )
                )
        return articles


class GDELTProvider:
    """$0 keyless GDELT DOC 2.0 public JSON fallback."""

    name = "gdelt"

    def __init__(self, config: BotConfig, fetch_fn: HttpFetchFn | None = None) -> None:
        self.config = config
        self._fetch = fetch_fn or (
            lambda u, h, b, t: _default_http_fetch(self.config, u, h, b, t)
        )

    def search(self, query: str, max_results: int = 8) -> list[NewsArticle]:
        params = urllib.parse.urlencode(
            {"query": query, "mode": "artlist", "maxrecords": max_results, "format": "json"}
        )
        url = f"https://api.gdeltproject.org/api/v2/doc/doc?{params}"
        headers = {"User-Agent": self.config.bot_user_agent, "Accept": "application/json"}
        status, text = self._fetch(url, headers, None, min(15.0, self.config.http_timeout_seconds))
        if status >= 400:
            raise RuntimeError(f"GDELT HTTP {status}")
        data = json.loads(text)
        articles: list[NewsArticle] = []
        for a in (data.get("articles") or [])[:max_results]:
            title = str(a.get("title") or "").strip()
            link = str(a.get("url") or "").strip()
            if title and link:
                articles.append(
                    NewsArticle(
                        title=title,
                        url=link,
                        summary=str(a.get("domain") or "GDELT news match"),
                        source=str(a.get("domain") or "gdelt"),
                        published_at=a.get("seendate"),
                        provider=self.name,
                    )
                )
        return articles


class RetrievalChain:
    """Executes configured news providers in priority order with strict offline & cutoff guards."""

    def __init__(
        self,
        providers: Sequence[NewsProvider],
        max_articles: int = 8,
        lookback_days: int = 30,
    ) -> None:
        self.providers = list(providers)
        self.max_articles = max_articles
        self.lookback_days = lookback_days

    @classmethod
    def from_config(
        cls,
        config: BotConfig,
        mock_fixtures: dict[str, list[NewsArticle]] | None = None,
    ) -> "RetrievalChain":
        if config.offline_mode or mock_fixtures is not None:
            return cls(
                [MockNewsProvider(mock_fixtures or {})],
                max_articles=config.max_news_articles,
                lookback_days=config.news_lookback_days,
            )
        providers: list[NewsProvider] = []
        if config.asknews_api_key or config.asknews_client_id or config.asknews_secret:
            providers.append(AskNewsProvider(config))
        if config.exa_api_key:
            providers.append(ExaProvider(config))
        if config.tavily_api_key:
            providers.append(TavilyProvider(config))
        if config.enable_free_news_fallback:
            providers.append(KeenableProvider(config))
            providers.append(GoogleNewsRSSProvider(config))
            providers.append(GDELTProvider(config))
        return cls(
            providers,
            max_articles=config.max_news_articles,
            lookback_days=config.news_lookback_days,
        )

    def retrieve(
        self,
        question: Question,
        cutoff_time: str | datetime | None = None,
    ) -> tuple[list[NewsArticle], list[str]]:
        """Retrieve, deduplicate, and cutoff-filter articles. Returns `(articles, warnings)`."""
        query = build_search_query(question)
        collected: list[NewsArticle] = []
        warnings: list[str] = []
        for provider in self.providers:
            try:
                hits = provider.search(query, max_results=self.max_articles)
                consume = getattr(provider, "consume_warnings", None)
                if callable(consume):
                    warnings.extend(consume())
                if hits:
                    collected.extend(hits)
                    filtered = filter_and_dedup_articles(
                        collected,
                        max_articles=self.max_articles,
                        cutoff_time=cutoff_time,
                        lookback_days=self.lookback_days if cutoff_time is None else None,
                        query=query,
                    )
                    if len(filtered) >= min(3, self.max_articles):
                        return filtered, warnings
            except Exception as exc:
                warnings.append(f"{provider.name}: {type(exc).__name__}: {exc}")
        return (
            filter_and_dedup_articles(
                collected,
                max_articles=self.max_articles,
                cutoff_time=cutoff_time,
                lookback_days=self.lookback_days if cutoff_time is None else None,
                query=query,
            ),
            warnings,
        )
