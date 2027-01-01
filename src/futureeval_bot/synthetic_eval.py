"""Offline synthetic calibration evaluation harness (Brier, log score, Metaculus baseline).

Zero external network access and zero live Metaculus data: evaluates calibration mechanics,
tail-mass log-score safety, and profile comparisons on deterministic synthetic questions.
"""

from __future__ import annotations

import math
import random
import statistics
from typing import Any, Mapping, Sequence

from .calibration import (
    CalibrationParams,
    calibrate_binary,
    calibrate_multiple_choice,
    calibrate_numeric_cdf,
    logit,
    sigmoid,
)
from .distributions import (
    build_numeric_cdf,
    clamp_binary_probability,
    normalize_multiple_choice,
    standardize_cdf,
)

SYNTHETIC_DISCLAIMER: str = (
    "SYNTHETIC DATA: tests scoring and calibration mechanics only; "
    "does NOT represent live Metaculus tournament outcomes or expected live prize rank."
)


def brier_score(probability: float, outcome: int) -> float:
    """Standard binary Brier score `(p - y)^2` (lower is better)."""
    if outcome not in (0, 1):
        raise ValueError(f"outcome must be 0 or 1, got {outcome!r}")
    p = float(probability)
    if not math.isfinite(p) or not (0.0 <= p <= 1.0):
        raise ValueError(f"probability must be in [0, 1], got {probability!r}")
    return (p - float(outcome)) ** 2


def binary_log_score(probability: float, outcome: int) -> float:
    """Natural-log proper score `ln(p_outcome)` (higher is better; finite for p in (0, 1))."""
    if outcome not in (0, 1):
        raise ValueError(f"outcome must be 0 or 1, got {outcome!r}")
    p_eff = float(probability) if outcome == 1 else (1.0 - float(probability))
    if p_eff <= 0.0:
        return float("-inf")
    return math.log(p_eff)


def binary_baseline(probability: float, outcome: int) -> float:
    """Metaculus binary baseline score: `100 * (log2(p_outcome) + 1)`."""
    if outcome not in (0, 1):
        raise ValueError(f"outcome must be 0 or 1, got {outcome!r}")
    p_eff = float(probability) if outcome == 1 else (1.0 - float(probability))
    if p_eff <= 0.0:
        return float("-inf")
    return 100.0 * (math.log2(p_eff) + 1.0)


def mc_brier_score(probs: Mapping[str, float], winner: str) -> float:
    """Multi-class Brier score `sum_k (p_k - I[k == winner])^2` (lower is better)."""
    if winner not in probs:
        raise ValueError(f"winner {winner!r} not in options")
    return sum((float(p) - (1.0 if opt == winner else 0.0)) ** 2 for opt, p in probs.items())


def mc_log_score(probs: Mapping[str, float], winner: str) -> float:
    """Natural-log proper score for multiple-choice `ln(p_winner)`."""
    if winner not in probs:
        raise ValueError(f"winner {winner!r} not in options")
    p_win = float(probs[winner])
    return math.log(p_win) if p_win > 0.0 else float("-inf")


def mc_baseline(p_winner: float, k: int) -> float:
    """Assumed multiple-choice baseline score `100 * ln(p_winner * K) / ln(K)`.

    Note: assumes uniform baseline `1/K`; Metaculus repo docs specify binary/continuous
    formulas explicitly while this MC formula is an assumed symmetric analogue.
    """
    if k <= 1:
        raise ValueError(f"mc_baseline requires k >= 2, got {k}")
    if p_winner <= 0.0:
        return float("-inf")
    return 100.0 * math.log(float(p_winner) * float(k)) / math.log(float(k))


def cdf_outcome_probability(
    cdf: Sequence[float],
    outcome_u: float,
    *,
    open_lower_bound: bool,
    open_upper_bound: bool,
) -> tuple[float, bool]:
    """Return `(mass, is_open_tail)` for a resolution at normalized location `outcome_u`."""
    inbound = len(cdf) - 1
    if outcome_u < 0.0:
        if not open_lower_bound:
            raise ValueError("Outcome below closed lower bound")
        return float(cdf[0]), True
    if outcome_u > 1.0:
        if not open_upper_bound:
            raise ValueError("Outcome above closed upper bound")
        return float(1.0 - cdf[-1]), True
    idx = min(inbound - 1, max(0, int(outcome_u * inbound)))
    return float(cdf[idx + 1] - cdf[idx]), False


def numeric_baseline(
    pmf_mass: float,
    inbound: int,
    *,
    n_open: int,
    is_open_tail: bool = False,
) -> float:
    """Metaculus continuous/discrete baseline score `100 * ln(pmf / baseline) / 2`."""
    if inbound < 1:
        raise ValueError(f"inbound must be >= 1, got {inbound}")
    if pmf_mass <= 0.0:
        return float("-inf")
    baseline = 0.05 if is_open_tail else (1.0 - 0.05 * n_open) / float(inbound)
    return 100.0 * math.log(pmf_mass / baseline) / 2.0


def bootstrap_mean_diff_ci(
    diffs: Sequence[float],
    *,
    n_boot: int = 500,
    seed: int = 2027,
) -> dict[str, float]:
    """Deterministic paired bootstrap 95% confidence interval for mean difference."""
    if not diffs:
        return {"mean": 0.0, "ci_lo": 0.0, "ci_hi": 0.0}
    rng = random.Random(seed)
    n = len(diffs)
    means: list[float] = []
    for _ in range(n_boot):
        sample = [diffs[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lo_idx = max(0, int(0.025 * n_boot))
    hi_idx = min(n_boot - 1, int(0.975 * n_boot))
    return {
        "mean": round(sum(diffs) / n, 4),
        "ci_lo": round(means[lo_idx], 4),
        "ci_hi": round(means[hi_idx], 4),
    }


def _generate_binary_suite(rng: random.Random, n: int) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for i in range(n):
        br = rng.uniform(0.08, 0.92)
        z_br = logit(br)
        z_true = z_br + rng.gauss(0.0, 1.35)
        p_true = sigmoid(z_true)
        outcome = 1 if rng.random() < p_true else 0
        # Overconfident synthetic LLM draws around true log-odds with occasional tail miss
        overconf = rng.uniform(1.25, 1.60)
        draws = [
            clamp_binary_probability(
                sigmoid(z_br + overconf * (z_true - z_br) + rng.gauss(0.0, 0.55)),
                min_prob=0.001,
                max_prob=0.999,
            )
            for _ in range(3)
        ]
        items.append(
            {
                "id": f"bin-{i:03d}",
                "base_rate": br,
                "draws": draws,
                "outcome": outcome,
                "horizon_days": rng.uniform(7.0, 180.0),
            }
        )
    return items


def _generate_numeric_suite(rng: random.Random, n: int) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for i in range(n):
        open_lo = (i % 3) != 0
        open_hi = (i % 4) != 0
        true_center = rng.uniform(0.25, 0.75)
        true_sd = rng.uniform(0.08, 0.16)
        # Include fat-tailed extreme outcomes (~8%) to exercise tail-mass floor guardrails
        if rng.random() < 0.08:
            shock = rng.choice((-1.0, 1.0)) * rng.uniform(0.35, 0.65)
            outcome_u = true_center + shock
        else:
            outcome_u = true_center + rng.gauss(0.0, true_sd)
        if not open_lo:
            outcome_u = max(0.005, outcome_u)
        if not open_hi:
            outcome_u = min(0.995, outcome_u)

        def _pcts(center: float, spread: float) -> dict[int, float]:
            zs = {1: -2.33, 10: -1.28, 50: 0.0, 90: 1.28, 99: 2.33}
            vals: dict[int, float] = {}
            prev = -1e9
            for k, z in zs.items():
                v = 100.0 * (center + spread * z)
                if not open_lo:
                    v = max(0.5, v)
                if not open_hi:
                    v = min(99.5, v)
                if v <= prev:
                    v = prev + 0.05
                vals[k] = v
                prev = v
            return vals

        # Narrow overconfident model CDFs vs wider base-rate CDF
        model_cdfs = [
            build_numeric_cdf(
                _pcts(
                    min(0.92, max(0.08, true_center + rng.gauss(0.0, 0.06))),
                    max(0.025, true_sd * rng.uniform(0.45, 0.70)),
                ),
                lower_bound=0.0,
                upper_bound=100.0,
                open_lower_bound=open_lo,
                open_upper_bound=open_hi,
                tail_mix_weight=0.0,
            )
            for _ in range(3)
        ]
        base_cdf = build_numeric_cdf(
            _pcts(0.50, 0.22),
            lower_bound=0.0,
            upper_bound=100.0,
            open_lower_bound=open_lo,
            open_upper_bound=open_hi,
            tail_mix_weight=0.0,
        )
        items.append(
            {
                "id": f"num-{i:03d}",
                "open_lower_bound": open_lo,
                "open_upper_bound": open_hi,
                "model_cdfs": model_cdfs,
                "base_cdf": base_cdf,
                "outcome_u": outcome_u,
                "horizon_days": rng.uniform(10.0, 150.0),
            }
        )
    return items


def _generate_mc_suite(rng: random.Random, n: int) -> list[dict[str, Any]]:
    options = ("A", "B", "C", "D")
    items: list[dict[str, Any]] = []
    for i in range(n):
        raw_logits = [rng.gauss(0.0, 1.1) for _ in options]
        m = max(raw_logits)
        exps = [math.exp(x - m) for x in raw_logits]
        s = sum(exps)
        true_p = [e / s for e in exps]
        u = rng.random()
        acc = 0.0
        winner = options[-1]
        for opt, p in zip(options, true_p):
            acc += p
            if u <= acc:
                winner = opt
                break
        # Overconfident sharpened model draws
        draws: list[dict[str, float]] = []
        for _ in range(3):
            sharp = [1.45 * math.log(max(p, 1e-4)) + rng.gauss(0.0, 0.55) for p in true_p]
            sm = max(sharp)
            se = [math.exp(x - sm) for x in sharp]
            ss = sum(se)
            draws.append({opt: se[j] / ss for j, opt in enumerate(options)})
        items.append(
            {
                "id": f"mc-{i:03d}",
                "options": options,
                "base_rate": {opt: 1.0 / len(options) for opt in options},
                "draws": draws,
                "winner": winner,
                "horizon_days": rng.uniform(10.0, 120.0),
            }
        )
    return items


def run_synthetic_eval(
    *,
    seed: int = 2027,
    n_per_type: int = 200,
    profiles: Sequence[str] = ("legacy", "spring_2027"),
) -> dict[str, Any]:
    """Run deterministic offline Brier/log/baseline evaluation across binary, numeric, and MC."""
    bin_suite = _generate_binary_suite(random.Random(seed + 1), n_per_type)
    num_suite = _generate_numeric_suite(random.Random(seed + 2), n_per_type)
    mc_suite = _generate_mc_suite(random.Random(seed + 3), n_per_type)

    profile_params = {p: CalibrationParams.from_profile(p) for p in profiles}
    strategy_names = ("raw_single", "naive_avg", *profiles)

    # ---- Binary ----
    bin_brier: dict[str, list[float]] = {s: [] for s in strategy_names}
    bin_log: dict[str, list[float]] = {s: [] for s in strategy_names}
    bin_base: dict[str, list[float]] = {s: [] for s in strategy_names}
    for q in bin_suite:
        y = q["outcome"]
        preds: dict[str, float] = {
            "raw_single": q["draws"][0],
            "naive_avg": clamp_binary_probability(sum(q["draws"]) / len(q["draws"])),
        }
        for pname, params in profile_params.items():
            preds[pname] = calibrate_binary(
                q["draws"],
                base_rate=q["base_rate"],
                horizon_days=q["horizon_days"],
                params=params,
            )["probability"]
        for s in strategy_names:
            bin_brier[s].append(brier_score(preds[s], y))
            bin_log[s].append(binary_log_score(preds[s], y))
            bin_base[s].append(binary_baseline(preds[s], y))

    # ---- Numeric ----
    num_log: dict[str, list[float]] = {s: [] for s in strategy_names}
    num_base: dict[str, list[float]] = {s: [] for s in strategy_names}
    num_min_mass: dict[str, float] = {s: 1.0 for s in strategy_names}
    for q in num_suite:
        ol, ou = q["open_lower_bound"], q["open_upper_bound"]
        n_open = int(ol) + int(ou)
        avg_raw = [sum(col) / len(q["model_cdfs"]) for col in zip(*q["model_cdfs"])]
        cdfs: dict[str, list[float]] = {
            "raw_single": q["model_cdfs"][0],
            "naive_avg": standardize_cdf(avg_raw, open_lower_bound=ol, open_upper_bound=ou),
        }
        for pname, params in profile_params.items():
            cdfs[pname] = calibrate_numeric_cdf(
                q["model_cdfs"],
                open_lower_bound=ol,
                open_upper_bound=ou,
                base_rate_cdf=q["base_cdf"],
                horizon_days=q["horizon_days"],
                params=params,
            )["continuous_cdf"]  # type: ignore[assignment]
        for s in strategy_names:
            mass, is_tail = cdf_outcome_probability(
                cdfs[s], q["outcome_u"], open_lower_bound=ol, open_upper_bound=ou
            )
            num_min_mass[s] = min(num_min_mass[s], mass)
            num_log[s].append(math.log(mass) if mass > 0.0 else float("-inf"))
            num_base[s].append(
                numeric_baseline(mass, len(cdfs[s]) - 1, n_open=n_open, is_open_tail=is_tail)
            )

    # ---- Multiple Choice ----
    mc_brier: dict[str, list[float]] = {s: [] for s in strategy_names}
    mc_log: dict[str, list[float]] = {s: [] for s in strategy_names}
    mc_base: dict[str, list[float]] = {s: [] for s in strategy_names}
    for q in mc_suite:
        opts = q["options"]
        winner = q["winner"]
        avg_mc = {opt: sum(d[opt] for d in q["draws"]) / len(q["draws"]) for opt in opts}
        dists: dict[str, dict[str, float]] = {
            "raw_single": normalize_multiple_choice(q["draws"][0], options=opts),
            "naive_avg": normalize_multiple_choice(avg_mc, options=opts),
        }
        for pname, params in profile_params.items():
            dists[pname] = calibrate_multiple_choice(
                q["draws"],
                options=opts,
                base_rate=q["base_rate"],
                horizon_days=q["horizon_days"],
                params=params,
            )["option_probabilities"]  # type: ignore[assignment]
        for s in strategy_names:
            mc_brier[s].append(mc_brier_score(dists[s], winner))
            mc_log[s].append(mc_log_score(dists[s], winner))
            mc_base[s].append(mc_baseline(dists[s][winner], len(opts)))

    def _agg(vals: Sequence[float]) -> dict[str, float]:
        return {
            "mean": round(statistics.fmean(vals), 4),
            "min": round(min(vals), 4),
            "all_finite": all(math.isfinite(v) for v in vals),
        }

    report: dict[str, Any] = {
        "disclaimer": SYNTHETIC_DISCLAIMER,
        "mc_baseline_note": "Assumed symmetric MC baseline 100 * ln(p_k * K) / ln(K); not explicitly published in repo docs.",
        "seed": seed,
        "n_per_type": n_per_type,
        "profiles": list(profiles),
        "binary": {
            s: {
                "brier": _agg(bin_brier[s]),
                "log_score": _agg(bin_log[s]),
                "baseline": _agg(bin_base[s]),
            }
            for s in strategy_names
        },
        "numeric": {
            s: {
                "log_score": _agg(num_log[s]),
                "baseline": _agg(num_base[s]),
                "min_outcome_mass": round(num_min_mass[s], 6),
            }
            for s in strategy_names
        },
        "multiple_choice": {
            s: {
                "brier": _agg(mc_brier[s]),
                "log_score": _agg(mc_log[s]),
                "baseline": _agg(mc_base[s]),
            }
            for s in strategy_names
        },
        "paired_vs_raw_single": {},
    }

    for pname in profiles:
        report["paired_vs_raw_single"][pname] = {
            "binary_brier_reduction": bootstrap_mean_diff_ci(
                [r - c for r, c in zip(bin_brier["raw_single"], bin_brier[pname])],
                seed=seed + 10,
            ),
            "binary_baseline_gain": bootstrap_mean_diff_ci(
                [c - r for r, c in zip(bin_base["raw_single"], bin_base[pname])],
                seed=seed + 11,
            ),
            "numeric_baseline_gain": bootstrap_mean_diff_ci(
                [c - r for r, c in zip(num_base["raw_single"], num_base[pname])],
                seed=seed + 12,
            ),
            "mc_brier_reduction": bootstrap_mean_diff_ci(
                [r - c for r, c in zip(mc_brier["raw_single"], mc_brier[pname])],
                seed=seed + 13,
            ),
            "mc_baseline_gain": bootstrap_mean_diff_ci(
                [c - r for r, c in zip(mc_base["raw_single"], mc_base[pname])],
                seed=seed + 14,
            ),
        }

    return report
