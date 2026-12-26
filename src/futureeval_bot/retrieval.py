"""Live news & base-rate retrieval chain with zero-cost public fallbacks and cutoff guard."""

from __future__ import annotations

import json
import re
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
    """Extract high-signal entities/keywords from a forecasting question title."""
    cleaned = re.sub(r"[^A-Za-z0-9.\-%$]+", " ", question.title)
    tokens: list[str] = []
    seen: set[str] = set()
    for tok in cleaned.split():
        low = tok.lower().strip(".,-:")
        if len(low) < 3 or low in _STOPWORDS or low in seen:
            continue
        seen.add(low)
        tokens.append(tok.strip(".,:"))
        if len(tokens) >= max_terms:
            break
    return " ".join(tokens) if tokens else question.title[:120]


def _normalize_url(url: str) -> str:
    parsed = urllib.parse.urlparse(url.strip())
    return urllib.parse.urlunparse(
        (parsed.scheme.lower(), parsed.netloc.lower(), parsed.path.rstrip("/"), "", "", "")
    )


def filter_and_dedup_articles(
    articles: Sequence[NewsArticle],
    max_articles: int = 8,
    cutoff_time: str | datetime | None = None,
    lookback_days: int | None = None,
    allow_undated: bool = False,
) -> list[NewsArticle]:
    """Deduplicate by URL/title and strictly block post-cutoff (and undated when cutoff set) articles."""
    cutoff_dt = cutoff_time if isinstance(cutoff_time, datetime) else parse_timestamp(cutoff_time)
    if cutoff_dt and cutoff_dt.tzinfo is None:
        cutoff_dt = cutoff_dt.replace(tzinfo=timezone.utc)
    min_dt: datetime | None = None
    if lookback_days is not None and lookback_days > 0:
        anchor = cutoff_dt or datetime.now(timezone.utc)
        min_dt = anchor - timedelta(days=lookback_days)

    kept: list[NewsArticle] = []
    seen_urls: set[str] = set()
    seen_titles: set[str] = set()
    for art in articles:
        art_dt = parse_timestamp(art.published_at)
        if cutoff_dt is not None:
            # Strict anti-leakage: block undated articles (unless opted in) and post-cutoff articles
            if art_dt is None and not allow_undated:
                continue
            if art_dt is not None and art_dt > cutoff_dt:
                continue
        if min_dt is not None and art_dt is not None and art_dt < min_dt:
            continue
        u_key = _normalize_url(art.url) if art.url else ""
        t_key = re.sub(r"\W+", " ", art.title.lower()).strip()[:90]
        if (u_key and u_key in seen_urls) or (t_key and t_key in seen_titles):
            continue
        if u_key:
            seen_urls.add(u_key)
        if t_key:
            seen_titles.add(t_key)
        kept.append(art)

    # Sort newest first when timestamps exist, preserving relevance tie-break
    kept.sort(
        key=lambda a: (
            parse_timestamp(a.published_at) or datetime(1970, 1, 1, tzinfo=timezone.utc),
            a.relevance_score,
        ),
        reverse=True,
    )
    return kept[:max_articles]


class NewsProvider(Protocol):
    name: str

    def search(self, query: str, max_results: int = 8) -> list[NewsArticle]:
        ...


HttpFetchFn = Callable[[str, dict[str, str], bytes | None, float], tuple[int, str]]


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
        with urllib.request.urlopen(req, timeout=timeout) as resp:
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


class AskNewsProvider:
    """AskNews `/v1/news/search` provider (supports Bearer api_key)."""

    name = "asknews"

    def __init__(self, config: BotConfig, fetch_fn: HttpFetchFn | None = None) -> None:
        self.config = config
        self._fetch = fetch_fn or (
            lambda u, h, b, t: _default_http_fetch(self.config, u, h, b, t)
        )

    def search(self, query: str, max_results: int = 8) -> list[NewsArticle]:
        if not self.config.asknews_api_key:
            return []
        params = urllib.parse.urlencode(
            {"query": query, "n_articles": max_results, "return_type": "dicts", "strategy": "latest news"}
        )
        url = f"https://api.asknews.app/v1/news/search?{params}"
        headers = {
            "Authorization": f"Bearer {self.config.asknews_api_key}",
            "Accept": "application/json",
            "User-Agent": self.config.bot_user_agent,
        }
        status, text = self._fetch(url, headers, None, self.config.http_timeout_seconds)
        if status >= 400:
            raise RuntimeError(f"AskNews HTTP {status}")
        data = json.loads(text)
        items = data.get("as_dicts") or data.get("results") or []
        return [
            NewsArticle(
                title=str(a.get("eng_title") or a.get("title") or ""),
                url=str(a.get("article_url") or a.get("url") or ""),
                summary=str(a.get("summary") or "")[:600],
                source=str(a.get("source_id") or a.get("source") or "asknews"),
                published_at=str(a.get("pub_date") or "") or None,
                provider=self.name,
            )
            for a in items[:max_results]
        ]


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
        if config.asknews_api_key:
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
                if hits:
                    collected.extend(hits)
                    filtered = filter_and_dedup_articles(
                        collected,
                        max_articles=self.max_articles,
                        cutoff_time=cutoff_time,
                        lookback_days=self.lookback_days if cutoff_time is None else None,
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
            ),
            warnings,
        )
