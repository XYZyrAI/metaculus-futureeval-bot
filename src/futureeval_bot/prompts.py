"""Structured superforecasting prompts with diverse reasoning personas."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Sequence

from .models import NewsArticle, Question

PERSONA_INSTRUCTIONS: dict[str, str] = {
    "outside_view_anchor": (
        "You are an outside-view base-rate specialist. Start strictly from historical "
        "reference classes, status-quo persistence rates, and structural priors before "
        "applying modest Bayesian updates for recent news. Penalize hype and narrative bias."
    ),
    "evidence_bayesian": (
        "You are an empirical Bayesian superforecaster. Quantify likelihood ratios for "
        "each concrete piece of evidence retrieved below, weigh source credibility and "
        "base rates explicitly, and adjust proportionally without ignoring resolution fine print."
    ),
    "adversarial_contrarian": (
        "You are a red-team adversarial forecaster. Actively steelman the surprising or "
        "contrarian outcome, inspect tail risks, ambiguous resolution edge cases, and "
        "consensus blind spots, while keeping your final probabilities calibrated."
    ),
}


def format_articles(articles: Sequence[NewsArticle], max_articles: int = 8) -> str:
    if not articles:
        return "No recent news articles retrieved. Rely primarily on base rates, historical trends, and resolution criteria."
    lines: list[str] = []
    for i, art in enumerate(articles[:max_articles], start=1):
        date_str = art.published_at or "date unknown"
        lines.append(
            f"[{i}] {art.title} ({art.source}, {date_str})\n"
            f"Summary: {art.summary.strip()}\n"
            f"URL: {art.url}"
        )
    return "\n\n".join(lines)


def _common_question_block(question: Question, articles: Sequence[NewsArticle], today: str) -> str:
    close = question.scheduled_close_time or "unspecified"
    resolve = question.scheduled_resolve_time or "unspecified"
    return (
        f"Today (UTC): {today}\n"
        f"Question: {question.title}\n"
        f"Close time: {close} | Scheduled resolve: {resolve}\n\n"
        f"Background:\n{question.description or '(none provided)'}\n\n"
        f"Resolution Criteria:\n{question.resolution_criteria or '(none provided)'}\n\n"
        f"Fine Print:\n{question.fine_print or '(none provided)'}\n\n"
        f"Retrieved Evidence:\n{format_articles(articles)}"
    )


def build_binary_prompt(
    question: Question,
    articles: Sequence[NewsArticle],
    persona: str = "evidence_bayesian",
    today: str | None = None,
) -> str:
    today_str = today or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    role = PERSONA_INSTRUCTIONS.get(persona, PERSONA_INSTRUCTIONS["evidence_bayesian"])
    return (
        f"{role}\n\n"
        f"{_common_question_block(question, articles, today_str)}\n\n"
        "Follow this exact forecasting workflow:\n"
        "1. Decomposition & Resolution Check: verify what exact event resolves YES vs NO and time remaining.\n"
        "2. Outside-View Base Rate: pick a relevant historical reference class and state an explicit base_rate (0.001-0.999).\n"
        "3. Evidence For / Against: list key concrete facts pulling upward vs downward.\n"
        "4. Steelmanned Counter-Argument: give the strongest argument against your initial leaning.\n"
        "5. Crucial Uncertainties: note what single development would flip your estimate.\n"
        "6. Calibrated Final Forecast: output ONLY a valid JSON object at the end of your response matching this schema:\n"
        '```json\n'
        '{\n'
        '  "base_rate": 0.30,\n'
        '  "probability": 0.35,\n'
        '  "confidence": 0.65,\n'
        '  "key_factors": ["factor 1", "factor 2"],\n'
        '  "reasoning_summary": "concise 2-4 sentence summary"\n'
        '}\n'
        '```'
    )


def build_numeric_prompt(
    question: Question,
    articles: Sequence[NewsArticle],
    persona: str = "evidence_bayesian",
    today: str | None = None,
) -> str:
    today_str = today or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    role = PERSONA_INSTRUCTIONS.get(persona, PERSONA_INSTRUCTIONS["evidence_bayesian"])
    scale_kind = "logarithmic (zero_point={})".format(question.zero_point) if question.zero_point is not None else "linear"
    lo_msg = (
        f"Lower bound {question.lower_bound} is OPEN (probability mass can lie below {question.lower_bound})."
        if question.open_lower_bound
        else f"Lower bound {question.lower_bound} is CLOSED (outcome cannot be below {question.lower_bound})."
    )
    hi_msg = (
        f"Upper bound {question.upper_bound} is OPEN (probability mass can lie above {question.upper_bound})."
        if question.open_upper_bound
        else f"Upper bound {question.upper_bound} is CLOSED (outcome cannot exceed {question.upper_bound})."
    )
    unit = question.unit or "infer from question text"
    return (
        f"{role}\n\n"
        f"{_common_question_block(question, articles, today_str)}\n\n"
        f"Question type: {question.question_type} | Scale: {scale_kind} | Units: {unit}\n"
        f"{lo_msg}\n{hi_msg}\n\n"
        "IMPORTANT: Avoid scientific notation, double-check units, keep percentile values strictly non-decreasing, "
        "and remember calibrated forecasters leave wide tails (p01-p99 and p10-p90) for unknown unknowns.\n\n"
        "Steps:\n"
        "1. Time remaining & status quo outcome if nothing changes.\n"
        "2. Outside-view base-rate distribution.\n"
        "3. Evidence pushing lower vs higher + expert/market expectations.\n"
        "4. Unexpected downside (p05) and upside (p95) tail scenarios.\n"
        "5. Output ONLY a valid JSON object at the end of your response matching this schema:\n"
        '```json\n'
        '{\n'
        '  "percentiles": {\n'
        '    "1": 0, "5": 0, "10": 0, "20": 0, "40": 0,\n'
        '    "50": 0, "60": 0, "80": 0, "90": 0, "95": 0, "99": 0\n'
        '  },\n'
        '  "confidence": 0.6,\n'
        '  "key_factors": ["factor 1", "factor 2"],\n'
        '  "reasoning_summary": "concise 2-4 sentence summary"\n'
        '}\n'
        '```'
    )


def build_multiple_choice_prompt(
    question: Question,
    articles: Sequence[NewsArticle],
    persona: str = "evidence_bayesian",
    today: str | None = None,
) -> str:
    today_str = today or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    role = PERSONA_INSTRUCTIONS.get(persona, PERSONA_INSTRUCTIONS["evidence_bayesian"])
    opts_list = list(question.options)
    sample_p = round(1.0 / max(1, len(opts_list)), 3)
    sample_map = ", ".join(f'"{o}": {sample_p}' for o in opts_list)
    return (
        f"{role}\n\n"
        f"{_common_question_block(question, articles, today_str)}\n\n"
        f"Exact options (must match verbatim): {opts_list}\n\n"
        "Steps:\n"
        "1. Decomposition & status quo option.\n"
        "2. Outside-view base rate across all options.\n"
        "3. Evidence favoring or eliminating each option.\n"
        "4. Unexpected/tail scenario preventing premature zeroing out.\n"
        "5. Output a valid JSON object at the end summing close to 1.0:\n"
        '```json\n'
        '{\n'
        f'  "base_rate_options": {{{sample_map}}},\n'
        f'  "option_probabilities": {{{sample_map}}},\n'
        '  "confidence": 0.6,\n'
        '  "key_factors": ["factor 1", "factor 2"],\n'
        '  "reasoning_summary": "concise 2-4 sentence summary"\n'
        '}\n'
        '```'
    )
