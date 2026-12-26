"""Generate deterministic offline calibrated benchmark fixtures for FutureEval backtesting.

IMPORTANT:
These 48 resolved questions (24 binary, 12 continuous numeric, 6 discrete numeric,
6 multiple-choice) are offline calibrated synthetic/historical-style fixtures with
strict temporal cutoffs (every mock news article has published_at <= cutoff_time).
They are NOT scraped live Metaculus tournament outcomes and carry zero lookahead
leakage and zero API/network calls.
"""

from __future__ import annotations

import json
import math
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

SEED = 20261227
ROOT = Path(__file__).resolve().parent.parent
OUTPUT_PATH = ROOT / "data" / "backtest_questions.json"

PERCENTILES = (1, 5, 10, 20, 40, 50, 60, 80, 90, 95, 99)
Z_SCORES = {
    1: -2.326347874,
    5: -1.644853627,
    10: -1.281551566,
    20: -0.841621234,
    40: -0.253347103,
    50: 0.0,
    60: 0.253347103,
    80: 0.841621234,
    90: 1.281551566,
    95: 1.644853627,
    99: 2.326347874,
}


def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def logit(p: float) -> float:
    p = max(1e-6, min(1.0 - 1e-6, p))
    return math.log(p / (1.0 - p))


def softmax(logits: list[float]) -> list[float]:
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    s = sum(exps)
    return [e / s for e in exps]


def round_sig(val: float, digits: int = 4) -> float:
    if not math.isfinite(val):
        return 0.0
    if abs(val) >= 1000:
        return round(val, 1)
    if abs(val) >= 10:
        return round(val, 2)
    return round(val, digits)


def make_timestamps(idx: int, horizon_days: int) -> tuple[str, str, str]:
    base = datetime(2026, 3, 1, 12, 0, tzinfo=timezone.utc) + timedelta(days=(idx * 5) % 150)
    publish = base - timedelta(days=min(14, max(3, horizon_days // 4)))
    cutoff = base
    resolve = base + timedelta(days=horizon_days)
    fmt = lambda dt: dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    return fmt(publish), fmt(cutoff), fmt(resolve)


def make_news(
    rng: random.Random,
    topic: str,
    cutoff_iso: str,
    domain: str,
    n_articles: int = 4,
    direction_hint: str = "mixed",
) -> list[dict[str, str]]:
    cutoff_dt = datetime.strptime(cutoff_iso, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    sources = {
        "geopolitics": ["Reuters", "Financial Times", "Associated Press", "Foreign Policy Brief"],
        "ai": ["MIT Tech Review", "ArXiv Digest", "The Information Wire", "IEEE Spectrum"],
        "macro": ["Bloomberg Brief", "FRED Data Notes", "Wall Street Digest", "BIS Quarterly"],
        "tech": ["TechCrunch Wire", "Semiconductor Daily", "Hacker News Digest", "Nikkei Tech"],
        "climate": ["Nature Climate Brief", "NOAA Status Note", "Carbon Brief", "IEA Energy Wire"],
        "science": ["Nature News", "ScienceDaily", "NASA Mission Log", "Lancet Brief"],
    }[domain]
    templates = {
        "positive": [
            f"Recent indicators strengthen near-term case for {topic}",
            f"Officials and analysts cite accelerating momentum around {topic}",
            f"Latest tracking data shows modest upside pressure on {topic}",
            f"Independent observers caution risks remain despite progress on {topic}",
        ],
        "negative": [
            f"New headwinds reduce likelihood of near-term shift in {topic}",
            f"Baseline tracking lags prior expectations for {topic}",
            f"Key stakeholders flag unresolved bottlenecks surrounding {topic}",
            f"Contrarian analysts argue tail upside remains possible for {topic}",
        ],
        "mixed": [
            f"Analysts remain divided on outlook for {topic}",
            f"New data offers conflicting signals ahead of milestone for {topic}",
            f"Outside-view historical comparison highlights high variance for {topic}",
            f"Updated briefing summarizes key upside and downside catalysts for {topic}",
        ],
    }
    headlines = templates[direction_hint]
    articles = []
    for i in range(n_articles):
        hours_before = rng.randint(4, 240)
        pub_dt = cutoff_dt - timedelta(hours=hours_before)
        articles.append(
            {
                "title": headlines[i % len(headlines)],
                "source": sources[i % len(sources)],
                "published_at": pub_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "summary": (
                    f"Pre-cutoff briefing ({hours_before}h before forecast cutoff) covering "
                    f"{topic}. Synthesizes historical frequency, recent reporting, and "
                    f"structural constraints without referencing post-cutoff events."
                ),
            }
        )
    articles.sort(key=lambda a: a["published_at"], reverse=True)
    return articles


def scale_forward(val: float, rmin: float, rmax: float, zero_point: float | None) -> float:
    if zero_point is None:
        return (val - rmin) / (rmax - rmin)
    return math.log((val - zero_point) / (rmin - zero_point)) / math.log(
        (rmax - zero_point) / (rmin - zero_point)
    )


def scale_inverse(u: float, rmin: float, rmax: float, zero_point: float | None) -> float:
    if zero_point is None:
        return rmin + u * (rmax - rmin)
    ratio = (rmax - zero_point) / (rmin - zero_point)
    return zero_point + (rmin - zero_point) * (ratio ** u)


def make_percentiles_in_norm(
    mean_u: float,
    std_u: float,
    rmin: float,
    rmax: float,
    zero_point: float | None,
    open_lower: bool,
    open_upper: bool,
    discrete: bool = False,
) -> dict[str, float]:
    out: dict[str, float] = {}
    prev = -math.inf
    for pct in PERCENTILES:
        u = mean_u + std_u * Z_SCORES[pct]
        low_u = -0.35 if open_lower else 0.002
        high_u = 1.35 if open_upper else 0.998
        u = max(low_u, min(high_u, u))
        if zero_point is not None:
            # Keep val strictly on valid side of zero_point
            if rmax > rmin and zero_point < rmin:
                u = max(-2.5, min(2.5, u))
        val = scale_inverse(u, rmin, rmax, zero_point)
        if not open_lower:
            val = max(rmin, val)
        if not open_upper:
            val = min(rmax, val)
        if discrete:
            val = float(round(val))
            if val < prev:
                val = prev
        elif val <= prev:
            eps = max(1e-4, abs(rmax - rmin) * 0.001)
            val = prev + eps
        if not open_upper and val > rmax:
            val = rmax
        prev = val
        out[str(pct)] = round_sig(val)
    # Guarantee monotonicity after rounding (non-decreasing for discrete, strictly increasing for continuous)
    keys = [str(p) for p in PERCENTILES]
    for i in range(1, len(keys)):
        if discrete:
            if out[keys[i]] < out[keys[i - 1]]:
                out[keys[i]] = out[keys[i - 1]]
        else:
            if out[keys[i]] <= out[keys[i - 1]]:
                bump = max(1e-4, abs(rmax - rmin) * 0.0005)
                candidate = out[keys[i - 1]] + bump
                if not open_upper and candidate > rmax:
                    candidate = rmax
                out[keys[i]] = round_sig(candidate)
    return out


BINARY_SPECS: list[tuple[str, str, int, float, float, str]] = [
    # (domain, title, horizon_days, base_rate, true_prob, topic)
    ("geopolitics", "Will Country A and Country B sign a formal maritime trade pact before quarter end?", 25, 0.30, 0.62, "maritime trade pact negotiations"),
    ("geopolitics", "Will an international peacekeeping mandate be extended for at least 6 months?", 14, 0.65, 0.84, "peacekeeping mandate renewal"),
    ("geopolitics", "Will sanctions on dual-use industrial exports be expanded before the summit deadline?", 75, 0.45, 0.31, "dual-use export sanctions"),
    ("geopolitics", "Will snap parliamentary elections be called in the coalition government within 120 days?", 120, 0.22, 0.14, "coalition snap election risk"),
    ("ai", "Will an open-weight model exceed 80% on the Verified Coding Benchmark suite before deadline?", 35, 0.35, 0.71, "open-weight coding benchmark milestone"),
    ("ai", "Will a top-3 AI lab announce an independent third-party safety eval framework with public weights?", 60, 0.40, 0.28, "public third-party AI safety evaluation"),
    ("ai", "Will EU AI Act enforcement issue its first formal fine exceeding EUR 1M?", 90, 0.25, 0.18, "EU AI Act enforcement fine"),
    ("ai", "Will multimodal agent API median token pricing drop by at least 35% in 150 days?", 150, 0.55, 0.74, "multimodal API pricing decline"),
    ("macro", "Will the Federal Reserve cut its target policy rate at the next scheduled FOMC meeting?", 18, 0.50, 0.36, "next FOMC policy rate cut"),
    ("macro", "Will US core CPI YoY print below 2.7% in the upcoming BLS monthly release?", 10, 0.38, 0.64, "US core CPI monthly print"),
    ("macro", "Will Eurozone headline inflation settle below 2.0% for two consecutive prints?", 110, 0.32, 0.24, "Eurozone consecutive sub-2% inflation"),
    ("macro", "Will Brent crude front-month settle above $95/bbl on any trading day before cutoff?", 45, 0.28, 0.43, "Brent crude $95 spike"),
    ("tech", "Will a major mobile OS ship native on-device MCP tool support in its public beta?", 80, 0.30, 0.52, "mobile OS native MCP beta"),
    ("tech", "Will leading-edge foundry 2nm commercial wafer shipments begin before target quarter end?", 140, 0.60, 0.79, "2nm foundry commercial shipments"),
    ("tech", "Will a consumer AR glasses release exceed 500k units in first-quarter sell-through?", 165, 0.18, 0.11, "consumer AR glasses sell-through"),
    ("tech", "Will a top-5 cloud provider experience a multi-region control-plane outage exceeding 2 hours?", 30, 0.20, 0.29, "cloud multi-region outage"),
    ("climate", "Will global sea surface temperature anomaly stay above +0.9C in the monthly NOAA report?", 12, 0.68, 0.87, "global SST anomaly threshold"),
    ("climate", "Will EU carbon allowance futures (EUA) close above EUR 85/t before deadline?", 55, 0.42, 0.57, "EU ETS carbon price threshold"),
    ("climate", "Will a grid-scale iron-air battery installation reach 100 MWh commercial commissioning?", 130, 0.35, 0.26, "iron-air grid battery commissioning"),
    ("climate", "Will Atlantic hurricane season record at least 3 Category 4+ storms by season close?", 95, 0.40, 0.61, "Category 4+ Atlantic hurricanes"),
    ("science", "Will an orbital heavy-lift rocket complete a booster catch on its next integrated flight test?", 20, 0.55, 0.76, "heavy-lift booster catch attempt"),
    ("science", "Will a Phase 3 mRNA therapeutic trial meet its primary efficacy endpoint upon readout?", 70, 0.48, 0.39, "Phase 3 mRNA trial readout"),
    ("science", "Will a new room-pressure superconductor claim pass independent multi-lab replication?", 180, 0.05, 0.03, "superconductor replication claim"),
    ("science", "Will global confirmed orbital launches exceed 280 for the tracking year?", 100, 0.58, 0.73, "annual orbital launch count"),
]

NUMERIC_SPECS: list[dict[str, Any]] = [
    # Linear closed (3)
    {
        "domain": "macro",
        "title": "What will the US unemployment rate (%) be in the upcoming jobs report?",
        "topic": "US unemployment rate",
        "horizon_days": 14,
        "range_min": 3.0,
        "range_max": 6.0,
        "zero_point": None,
        "open_lower": False,
        "open_upper": False,
        "base_mean_u": 0.40,
        "base_std_u": 0.14,
        "true_mean_u": 0.46,
        "true_std_u": 0.075,
        "unit": "%",
    },
    {
        "domain": "ai",
        "title": "What score (%) will the top open-weight model achieve on GPQA-Diamond at close?",
        "topic": "GPQA-Diamond open-weight score",
        "horizon_days": 45,
        "range_min": 40.0,
        "range_max": 95.0,
        "zero_point": None,
        "open_lower": False,
        "open_upper": False,
        "base_mean_u": 0.52,
        "base_std_u": 0.16,
        "true_mean_u": 0.64,
        "true_std_u": 0.09,
        "unit": "%",
    },
    {
        "domain": "climate",
        "title": "What will renewable electricity share (%) in Germany be for the target quarter?",
        "topic": "Germany renewable electricity share",
        "horizon_days": 90,
        "range_min": 40.0,
        "range_max": 85.0,
        "zero_point": None,
        "open_lower": False,
        "open_upper": False,
        "base_mean_u": 0.48,
        "base_std_u": 0.18,
        "true_mean_u": 0.55,
        "true_std_u": 0.11,
        "unit": "%",
    },
    # Linear open bounds (3)
    {
        "domain": "macro",
        "title": "What will US 10-year Treasury yield (%) be on the final business day of the quarter?",
        "topic": "US 10Y Treasury yield",
        "horizon_days": 60,
        "range_min": 2.5,
        "range_max": 6.0,
        "zero_point": None,
        "open_lower": True,
        "open_upper": True,
        "base_mean_u": 0.50,
        "base_std_u": 0.18,
        "true_mean_u": 0.42,
        "true_std_u": 0.12,
        "unit": "%",
    },
    {
        "domain": "tech",
        "title": "What will quarterly global EV deliveries (millions) reach?",
        "topic": "quarterly global EV deliveries",
        "horizon_days": 85,
        "range_min": 3.0,
        "range_max": 7.5,
        "zero_point": None,
        "open_lower": False,
        "open_upper": True,
        "base_mean_u": 0.55,
        "base_std_u": 0.17,
        "true_mean_u": 0.68,
        "true_std_u": 0.13,
        "unit": "M units",
        "force_outside_high": False,
    },
    {
        "domain": "climate",
        "title": "What will the global mean temperature anomaly (C, vs 1951-1980) print for the quarter?",
        "topic": "global temperature anomaly",
        "horizon_days": 30,
        "range_min": 0.8,
        "range_max": 1.8,
        "zero_point": None,
        "open_lower": True,
        "open_upper": True,
        "base_mean_u": 0.58,
        "base_std_u": 0.18,
        "true_mean_u": 0.72,
        "true_std_u": 0.14,
        "unit": "C",
    },
    # Log-scale (zero_point set) closed & open (6)
    {
        "domain": "ai",
        "title": "How many million active weekly developers will use the open coding CLI tool?",
        "topic": "open coding CLI weekly active devs",
        "horizon_days": 120,
        "range_min": 0.5,
        "range_max": 50.0,
        "zero_point": 0.0,
        "open_lower": True,
        "open_upper": True,
        "base_mean_u": 0.45,
        "base_std_u": 0.20,
        "true_mean_u": 0.58,
        "true_std_u": 0.15,
        "unit": "M devs",
    },
    {
        "domain": "tech",
        "title": "What will the total monthly API inference revenue ($M) be for the flagship open platform?",
        "topic": "API inference monthly revenue",
        "horizon_days": 150,
        "range_min": 10.0,
        "range_max": 1000.0,
        "zero_point": 0.0,
        "open_lower": False,
        "open_upper": True,
        "base_mean_u": 0.50,
        "base_std_u": 0.22,
        "true_mean_u": 0.62,
        "true_std_u": 0.16,
        "unit": "$M",
    },
    {
        "domain": "science",
        "title": "What will total verified mass (metric tons) placed into LEO by private launchers reach in H1?",
        "topic": "H1 private LEO payload mass",
        "horizon_days": 105,
        "range_min": 100.0,
        "range_max": 5000.0,
        "zero_point": 0.0,
        "open_lower": False,
        "open_upper": True,
        "base_mean_u": 0.54,
        "base_std_u": 0.19,
        "true_mean_u": 0.49,
        "true_std_u": 0.13,
        "unit": "t",
    },
    {
        "domain": "macro",
        "title": "What will total monthly stablecoin settlement volume ($B) average during the month?",
        "topic": "monthly stablecoin settlement volume",
        "horizon_days": 40,
        "range_min": 50.0,
        "range_max": 2000.0,
        "zero_point": 0.0,
        "open_lower": True,
        "open_upper": True,
        "base_mean_u": 0.48,
        "base_std_u": 0.17,
        "true_mean_u": 0.38,
        "true_std_u": 0.12,
        "unit": "$B",
    },
    {
        "domain": "geopolitics",
        "title": "How many thousand tons of sovereign gold net purchases will central banks report for Q2?",
        "topic": "central bank net gold purchases",
        "horizon_days": 75,
        "range_min": 10.0,
        "range_max": 800.0,
        "zero_point": -50.0,  # Shifted negative zero_point tests general log scaling
        "open_lower": True,
        "open_upper": True,
        "base_mean_u": 0.55,
        "base_std_u": 0.18,
        "true_mean_u": 0.63,
        "true_std_u": 0.14,
        "unit": "kt",
    },
    {
        "domain": "science",
        "title": "What peak solar flux (sfu) will occur during the next 60-day monitoring window?",
        "topic": "peak solar flux index",
        "horizon_days": 60,
        "range_min": 120.0,
        "range_max": 320.0,
        "zero_point": 60.0,  # Shifted positive zero_point
        "open_lower": False,
        "open_upper": False,
        "base_mean_u": 0.46,
        "base_std_u": 0.17,
        "true_mean_u": 0.57,
        "true_std_u": 0.13,
        "unit": "sfu",
    },
]

DISCRETE_SPECS: list[dict[str, Any]] = [
    {
        "domain": "macro",
        "title": "How many 25bp rate cuts will the ECB enact during the next 6 scheduled meetings?",
        "topic": "ECB 25bp rate cut count",
        "horizon_days": 140,
        "range_min": 0.0,
        "range_max": 6.0,
        "inbound_outcome_count": 6,
        "open_lower": False,
        "open_upper": False,
        "base_mean_u": 0.45,
        "base_std_u": 0.22,
        "true_mean_u": 0.35,
        "true_std_u": 0.15,
    },
    {
        "domain": "geopolitics",
        "title": "How many UN Security Council resolutions on the region will pass this quarter?",
        "topic": "UNSC regional resolution count",
        "horizon_days": 70,
        "range_min": 0.0,
        "range_max": 10.0,
        "inbound_outcome_count": 10,
        "open_lower": False,
        "open_upper": True,
        "base_mean_u": 0.32,
        "base_std_u": 0.20,
        "true_mean_u": 0.44,
        "true_std_u": 0.16,
    },
    {
        "domain": "ai",
        "title": "How many frontier labs will release an open-weight model >100B params before deadline?",
        "topic": "open-weight >100B lab releases",
        "horizon_days": 95,
        "range_min": 0.0,
        "range_max": 12.0,
        "inbound_outcome_count": 12,
        "open_lower": False,
        "open_upper": True,
        "base_mean_u": 0.42,
        "base_std_u": 0.19,
        "true_mean_u": 0.56,
        "true_std_u": 0.14,
    },
    {
        "domain": "science",
        "title": "How many successful crewed orbital launches will occur in the tracking half-year?",
        "topic": "crewed orbital launches",
        "horizon_days": 115,
        "range_min": 2.0,
        "range_max": 14.0,
        "inbound_outcome_count": 12,
        "open_lower": True,
        "open_upper": True,
        "base_mean_u": 0.48,
        "base_std_u": 0.18,
        "true_mean_u": 0.41,
        "true_std_u": 0.13,
    },
    {
        "domain": "tech",
        "title": "How many top-20 npm packages will report a critical supply-chain advisory in 30 days?",
        "topic": "critical npm supply-chain advisories",
        "horizon_days": 30,
        "range_min": 0.0,
        "range_max": 8.0,
        "inbound_outcome_count": 8,
        "open_lower": False,
        "open_upper": True,
        "base_mean_u": 0.25,
        "base_std_u": 0.18,
        "true_mean_u": 0.34,
        "true_std_u": 0.14,
    },
    {
        "domain": "climate",
        "title": "How many named storms will form in the Eastern Pacific during the 45-day window?",
        "topic": "Eastern Pacific named storms",
        "horizon_days": 45,
        "range_min": 0.0,
        "range_max": 15.0,
        "inbound_outcome_count": 15,
        "open_lower": False,
        "open_upper": True,
        "base_mean_u": 0.40,
        "base_std_u": 0.19,
        "true_mean_u": 0.50,
        "true_std_u": 0.14,
    },
]

MC_SPECS: list[dict[str, Any]] = [
    {
        "domain": "macro",
        "title": "Which central bank will deliver the first cumulative 50bp cut cycle?",
        "topic": "first central bank 50bp cut",
        "horizon_days": 65,
        "options": ["Federal Reserve", "ECB", "Bank of England", "Bank of Canada"],
        "base_probs": [0.28, 0.30, 0.18, 0.24],
        "true_probs": [0.16, 0.42, 0.12, 0.30],
    },
    {
        "domain": "ai",
        "title": "Which model family will top the coding agent leaderboard at close?",
        "topic": "coding agent leaderboard winner",
        "horizon_days": 40,
        "options": ["Frontier-A", "Frontier-B", "Frontier-C", "OpenWeight-D"],
        "base_probs": [0.35, 0.30, 0.22, 0.13],
        "true_probs": [0.46, 0.26, 0.14, 0.14],
    },
    {
        "domain": "geopolitics",
        "title": "What outcome will the bilateral trade negotiation reach by deadline?",
        "topic": "bilateral trade negotiation outcome",
        "horizon_days": 95,
        "options": ["Full Agreement", "Partial Interim Deal", "Extended Talks", "Breakdown/Tariffs"],
        "base_probs": [0.12, 0.33, 0.37, 0.18],
        "true_probs": [0.06, 0.24, 0.48, 0.22],
    },
    {
        "domain": "tech",
        "title": "Which packaging standard will see the highest share of new AI agent releases?",
        "topic": "AI agent packaging standard",
        "horizon_days": 120,
        "options": ["MCP Registry", "npm CLI Bundles", "PyPI Wheels", "Docker Images", "Other"],
        "base_probs": [0.28, 0.20, 0.26, 0.18, 0.08],
        "true_probs": [0.40, 0.14, 0.22, 0.17, 0.07],
    },
    {
        "domain": "climate",
        "title": "Which energy source will add the most net GW globally in the target quarter?",
        "topic": "top global net GW energy addition",
        "horizon_days": 100,
        "options": ["Utility Solar", "Distributed Solar", "Onshore Wind", "Natural Gas"],
        "base_probs": [0.45, 0.25, 0.18, 0.12],
        "true_probs": [0.56, 0.24, 0.13, 0.07],
    },
    {
        "domain": "science",
        "title": "When will the flagship planetary mission execute its orbital insertion burn?",
        "topic": "planetary mission orbital insertion window",
        "horizon_days": 150,
        "options": ["On Schedule", "1-30 Days Late", "31-90 Days Late", "Delayed >90 Days"],
        "base_probs": [0.30, 0.35, 0.22, 0.13],
        "true_probs": [0.18, 0.29, 0.33, 0.20],
    },
]


def build_dataset() -> dict[str, Any]:
    rng = random.Random(SEED)
    questions: list[dict[str, Any]] = []
    q_idx = 0

    # --- 24 Binary Questions ---
    for i, (domain, title, horizon_days, base_rate, true_prob, topic) in enumerate(BINARY_SPECS):
        q_idx += 1
        pub, cut, res = make_timestamps(q_idx, horizon_days)
        resolved_yes = 1 if rng.random() < true_prob else 0
        # Ensure dataset has balanced news hints correlating weakly with true_prob vs base_rate
        diff = true_prob - base_rate
        hint = "positive" if diff > 0.08 else ("negative" if diff < -0.08 else "mixed")

        # Simulate 3 correlated noisy overconfident LLM draws (shared news shock + model noise)
        true_l = logit(true_prob)
        base_l = logit(base_rate)
        # Models see a noisy blend of true latent + base rate + shared news error
        shared_err = rng.gauss(0.0, 0.52)
        # Typical LLM raw overconfidence: slope ~1.40 on inside-view logit shift
        model_specs = [
            ("model_claude_like", 0.08, 0.38, 1.42),
            ("model_gpt_like", -0.06, 0.42, 1.50),
            ("model_gemini_like", 0.02, 0.55, 1.32),
        ]
        model_draws = []
        for slot, bias, ind_sd, overconf in model_specs:
            signal_l = true_l + shared_err + rng.gauss(bias, ind_sd)
            # Raw uncalibrated LLM slightly ignores base rate and exaggerates signal
            raw_l = base_l + overconf * (signal_l - base_l)
            raw_p = round(max(0.002, min(0.998, sigmoid(raw_l))), 4)
            model_draws.append(
                {
                    "model_name": slot,
                    "probability": raw_p,
                    "confidence": round(max(0.3, min(0.95, 0.55 + abs(raw_p - 0.5) * 0.7)), 3),
                }
            )

        questions.append(
            {
                "id": 9000 + q_idx,
                "post_id": 50000 + q_idx,
                "question_id": 40000 + q_idx,
                "type": "binary",
                "domain": domain,
                "split": "train" if i % 2 == 0 else "test",
                "title": title,
                "description": f"Offline benchmark fixture assessing probability of {topic}.",
                "resolution_criteria": "Resolves YES if official primary-source reporting confirms the event before resolve_time; otherwise NO.",
                "publish_time": pub,
                "cutoff_time": cut,
                "resolve_time": res,
                "horizon_days": horizon_days,
                "base_rate": base_rate,
                "news_articles": make_news(rng, topic, cut, domain, 4, hint),
                "model_draws": model_draws,
                "true_latent_prob": true_prob,
                "true_resolution": resolved_yes,
            }
        )

    # --- 12 Continuous Numeric Questions ---
    for i, spec in enumerate(NUMERIC_SPECS):
        q_idx += 1
        pub, cut, res = make_timestamps(q_idx, spec["horizon_days"])
        rmin = spec["range_min"]
        rmax = spec["range_max"]
        zp = spec["zero_point"]
        open_l = spec["open_lower"]
        open_u = spec["open_upper"]

        # Sample true resolution in normalized [0, 1] space (allowing outside bounds when open)
        true_u = rng.gauss(spec["true_mean_u"], spec["true_std_u"])
        # Inject one genuine tail upset on open-upper log question to punish narrow CDFs
        if i == 7:
            true_u = 1.06
        elif not open_l:
            true_u = max(0.005, true_u)
        if not open_u:
            true_u = min(0.995, true_u)
        # Keep within reasonable domain for positive log values
        if zp is not None and zp < rmin:
            true_u = max(-0.20, min(1.25, true_u))
        true_val = round_sig(scale_inverse(true_u, rmin, rmax, zp))

        base_pcts = make_percentiles_in_norm(
            spec["base_mean_u"], spec["base_std_u"], rmin, rmax, zp, open_l, open_u, False
        )
        shared_u_err = rng.gauss(0.0, 0.065)
        model_specs = [
            ("model_claude_like", 0.02, 0.045, 0.62),
            ("model_gpt_like", -0.025, 0.055, 0.56),
            ("model_gemini_like", 0.005, 0.065, 0.66),
        ]
        model_draws = []
        for slot, bias_u, ind_u_sd, spread_factor in model_specs:
            est_mean = spec["true_mean_u"] + shared_u_err + rng.gauss(bias_u, ind_u_sd)
            # Raw LLMs are classically under-dispersed (spread ~56-66% of true uncertainty)
            est_std = max(0.035, spec["true_std_u"] * spread_factor)
            pcts = make_percentiles_in_norm(est_mean, est_std, rmin, rmax, zp, open_l, open_u, False)
            model_draws.append(
                {
                    "model_name": slot,
                    "percentiles": pcts,
                    "confidence": round(max(0.35, min(0.92, 0.72 - est_std)), 3),
                }
            )

        diff = spec["true_mean_u"] - spec["base_mean_u"]
        hint = "positive" if diff > 0.06 else ("negative" if diff < -0.06 else "mixed")
        questions.append(
            {
                "id": 9000 + q_idx,
                "post_id": 50000 + q_idx,
                "question_id": 40000 + q_idx,
                "type": "numeric",
                "domain": spec["domain"],
                "split": "train" if i % 2 == 0 else "test",
                "title": spec["title"],
                "description": f"Continuous numeric offline fixture for {spec['topic']} ({spec['unit']}).",
                "resolution_criteria": "Resolves to the first official published value prior to resolution window close.",
                "unit": spec["unit"],
                "publish_time": pub,
                "cutoff_time": cut,
                "resolve_time": res,
                "horizon_days": spec["horizon_days"],
                "scaling": {
                    "range_min": rmin,
                    "range_max": rmax,
                    "zero_point": zp,
                },
                "open_lower_bound": open_l,
                "open_upper_bound": open_u,
                "base_rate": {"percentiles": base_pcts},
                "news_articles": make_news(rng, spec["topic"], cut, spec["domain"], 4, hint),
                "model_draws": model_draws,
                "true_latent_dist": {"mean_u": spec["true_mean_u"], "std_u": spec["true_std_u"]},
                "true_resolution": true_val,
            }
        )

    # --- 6 Discrete Numeric Questions ---
    for i, spec in enumerate(DISCRETE_SPECS):
        q_idx += 1
        pub, cut, res = make_timestamps(q_idx, spec["horizon_days"])
        rmin = spec["range_min"]
        rmax = spec["range_max"]
        open_l = spec["open_lower"]
        open_u = spec["open_upper"]

        true_u = rng.gauss(spec["true_mean_u"], spec["true_std_u"])
        raw_true = round(scale_inverse(true_u, rmin, rmax, None))
        if not open_l:
            raw_true = max(int(rmin), raw_true)
        if not open_u:
            raw_true = min(int(rmax), raw_true)
        true_val = float(raw_true)

        base_pcts = make_percentiles_in_norm(
            spec["base_mean_u"], spec["base_std_u"], rmin, rmax, None, open_l, open_u, True
        )
        shared_u_err = rng.gauss(0.0, 0.07)
        model_specs = [
            ("model_claude_like", 0.02, 0.05, 0.64),
            ("model_gpt_like", -0.02, 0.06, 0.58),
            ("model_gemini_like", 0.01, 0.07, 0.68),
        ]
        model_draws = []
        for slot, bias_u, ind_u_sd, spread_factor in model_specs:
            est_mean = spec["true_mean_u"] + shared_u_err + rng.gauss(bias_u, ind_u_sd)
            est_std = max(0.04, spec["true_std_u"] * spread_factor)
            pcts = make_percentiles_in_norm(est_mean, est_std, rmin, rmax, None, open_l, open_u, True)
            model_draws.append(
                {
                    "model_name": slot,
                    "percentiles": pcts,
                    "confidence": round(max(0.35, min(0.9, 0.70 - est_std)), 3),
                }
            )

        diff = spec["true_mean_u"] - spec["base_mean_u"]
        hint = "positive" if diff > 0.06 else ("negative" if diff < -0.06 else "mixed")
        questions.append(
            {
                "id": 9000 + q_idx,
                "post_id": 50000 + q_idx,
                "question_id": 40000 + q_idx,
                "type": "discrete",
                "domain": spec["domain"],
                "split": "train" if i % 2 == 0 else "test",
                "title": spec["title"],
                "description": f"Discrete integer numeric offline fixture for {spec['topic']}.",
                "resolution_criteria": "Resolves to the exact integer count verified by primary source records.",
                "publish_time": pub,
                "cutoff_time": cut,
                "resolve_time": res,
                "horizon_days": spec["horizon_days"],
                "scaling": {
                    "range_min": rmin,
                    "range_max": rmax,
                    "zero_point": None,
                },
                "inbound_outcome_count": spec["inbound_outcome_count"],
                "open_lower_bound": open_l,
                "open_upper_bound": open_u,
                "base_rate": {"percentiles": base_pcts},
                "news_articles": make_news(rng, spec["topic"], cut, spec["domain"], 4, hint),
                "model_draws": model_draws,
                "true_latent_dist": {"mean_u": spec["true_mean_u"], "std_u": spec["true_std_u"]},
                "true_resolution": true_val,
            }
        )

    # --- 6 Multiple-Choice Questions ---
    for i, spec in enumerate(MC_SPECS):
        q_idx += 1
        pub, cut, res = make_timestamps(q_idx, spec["horizon_days"])
        opts = spec["options"]
        true_probs = spec["true_probs"]
        base_probs = spec["base_probs"]

        r = rng.random()
        cum = 0.0
        win_idx = len(opts) - 1
        for k, p in enumerate(true_probs):
            cum += p
            if r <= cum:
                win_idx = k
                break
        true_res = opts[win_idx]

        true_logits = [math.log(max(1e-6, p)) for p in true_probs]
        base_logits = [math.log(max(1e-6, p)) for p in base_probs]
        shared_vec = [rng.gauss(0.0, 0.36) for _ in opts]
        model_specs = [
            ("model_claude_like", 0.30, 1.45),
            ("model_gpt_like", 0.34, 1.55),
            ("model_gemini_like", 0.42, 1.35),
        ]
        model_draws = []
        for slot, ind_sd, overconf in model_specs:
            raw_logits = []
            for k in range(len(opts)):
                sig_l = true_logits[k] + shared_vec[k] + rng.gauss(0.0, ind_sd)
                raw_logits.append(base_logits[k] + overconf * (sig_l - base_logits[k]))
            ps = softmax(raw_logits)
            # Round & adjust to sum exactly 1.0
            rounded = [round(max(0.002, p), 4) for p in ps]
            s = sum(rounded)
            rounded = [round(p / s, 4) for p in rounded]
            rounded[0] = round(rounded[0] + (1.0 - sum(rounded)), 4)
            model_draws.append(
                {
                    "model_name": slot,
                    "probabilities": dict(zip(opts, rounded)),
                    "confidence": round(max(0.35, min(0.92, max(rounded))), 3),
                }
            )

        questions.append(
            {
                "id": 9000 + q_idx,
                "post_id": 50000 + q_idx,
                "question_id": 40000 + q_idx,
                "type": "multiple_choice",
                "domain": spec["domain"],
                "split": "train" if i % 2 == 0 else "test",
                "title": spec["title"],
                "description": f"Multiple-choice offline fixture for {spec['topic']}.",
                "resolution_criteria": "Resolves to the single mutually exclusive option confirmed at resolve_time.",
                "publish_time": pub,
                "cutoff_time": cut,
                "resolve_time": res,
                "horizon_days": spec["horizon_days"],
                "options": opts,
                "base_rate": {"probabilities": dict(zip(opts, base_probs))},
                "news_articles": make_news(rng, spec["topic"], cut, spec["domain"], 4, "mixed"),
                "model_draws": model_draws,
                "true_latent_probs": dict(zip(opts, true_probs)),
                "true_resolution": true_res,
            }
        )

    counts = {
        "total": len(questions),
        "binary": sum(1 for q in questions if q["type"] == "binary"),
        "numeric": sum(1 for q in questions if q["type"] == "numeric"),
        "discrete": sum(1 for q in questions if q["type"] == "discrete"),
        "multiple_choice": sum(1 for q in questions if q["type"] == "multiple_choice"),
        "train": sum(1 for q in questions if q["split"] == "train"),
        "test": sum(1 for q in questions if q["split"] == "test"),
    }

    return {
        "schema_version": "1.0.0",
        "dataset_name": "futureeval_offline_calibrated_benchmark_v1",
        "seed": SEED,
        "disclaimer": (
            "Offline calibrated historical/synthetic fixtures generated deterministically "
            "with strict temporal cutoffs (all mock news published_at <= cutoff_time) and "
            "zero lookahead leakage. Not live Metaculus tournament outcomes. Raw model draws "
            "simulate empirically documented LLM behaviors (correlated shared-news errors, "
            "logit overconfidence ~1.32-1.55x, and narrow numeric spread ~0.56-0.68x)."
        ),
        "counts": counts,
        "questions": questions,
    }


def main() -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    data = build_dataset()
    OUTPUT_PATH.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUTPUT_PATH} -> {data['counts']}")


if __name__ == "__main__":
    main()
