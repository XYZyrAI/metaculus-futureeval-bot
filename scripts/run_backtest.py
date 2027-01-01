"""Offline zero-spend backtest harness for FutureEval Bot.

Guarantees:
- Forces OFFLINE_MODE=true before importing bot modules.
- Monkeypatches socket.socket.connect, socket.create_connection, and
  urllib.request.urlopen to FAIL HARD if any outbound network call is attempted.
- Calls the real `src/futureeval_bot/` calibration & distribution functions directly.
- Evaluates 4 strategies side-by-side on identical fixtures and model draws, plus
  a train/test sensitivity sweep over (extremize_d, base_rate_alpha) and 3
  calibration stress regimes.
"""

from __future__ import annotations

import json
import math
import os
import random
import socket
import statistics
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Hard offline guard MUST activate before importing anything else from src/
os.environ["OFFLINE_MODE"] = "true"
os.environ["DRY_RUN"] = "true"

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

DATA_PATH = ROOT / "data" / "backtest_questions.json"
REPORTS_DIR = ROOT / "reports"
RESULTS_JSON = REPORTS_DIR / "backtest_results.json"
REPORT_MD = REPORTS_DIR / "BACKTEST_REPORT.md"

_ORIG_CONNECT = socket.socket.connect
_ORIG_CREATE_CONN = socket.create_connection
_ORIG_URLOPEN = urllib.request.urlopen


def _blocked_network(*args: Any, **kwargs: Any) -> Any:
    raise RuntimeError("OFFLINE_GUARD_VIOLATION: outbound network call attempted during backtest!")


def install_network_block() -> bool:
    socket.socket.connect = _blocked_network  # type: ignore[method-assign]
    socket.create_connection = _blocked_network  # type: ignore[assignment]
    urllib.request.urlopen = _blocked_network  # type: ignore[assignment]
    # Verify the block actually fires
    try:
        urllib.request.urlopen("https://www.metaculus.com/api/posts/", timeout=1)
        return False
    except RuntimeError as exc:
        return "OFFLINE_GUARD_VIOLATION" in str(exc)


def remove_network_block() -> None:
    socket.socket.connect = _ORIG_CONNECT  # type: ignore[method-assign]
    socket.create_connection = _ORIG_CREATE_CONN  # type: ignore[assignment]
    urllib.request.urlopen = _ORIG_URLOPEN  # type: ignore[assignment]


from futureeval_bot.calibration import (  # noqa: E402
    CalibrationParams,
    calibrate_binary,
    calibrate_multiple_choice,
    logit,
    sigmoid,
)
from futureeval_bot.distributions import (  # noqa: E402
    clamp_binary_probability,
    nominal_to_cdf_location,
    normalize_multiple_choice,
    standardize_cdf,
)
from futureeval_bot.ensemble import build_question_cdf, pool_numeric_forecast  # noqa: E402
from futureeval_bot.models import Question  # noqa: E402


# ---------------------------- Proper Scoring Metrics ----------------------------

def binary_brier(p: float, y: int) -> float:
    return (p - y) ** 2


def binary_log_loss(p: float, y: int) -> float:
    cp = max(1e-6, min(1.0 - 1e-6, p))
    return -(y * math.log(cp) + (1 - y) * math.log(1.0 - cp))


def binary_baseline_score(p: float, y: int) -> float:
    """Metaculus binary Baseline Score: 100 * (ln(p_outcome) - ln(0.5)) / ln(2)."""
    cp = max(1e-6, min(1.0 - 1e-6, p))
    p_out = cp if y == 1 else (1.0 - cp)
    return 100.0 * (math.log(p_out) - math.log(0.5)) / math.log(2.0)


def expected_calibration_error(preds: list[float], outcomes: list[int], n_bins: int = 10) -> tuple[float, list[dict[str, Any]]]:
    n = len(preds)
    if n == 0:
        return 0.0, []
    ece = 0.0
    bins_out: list[dict[str, Any]] = []
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        idxs = [i for i, p in enumerate(preds) if (lo <= p < hi) or (b == n_bins - 1 and p == 1.0)]
        cnt = len(idxs)
        if cnt == 0:
            bins_out.append({"bin_low": lo, "bin_high": hi, "count": 0, "mean_pred": None, "obs_rate": None})
            continue
        mp = sum(preds[i] for i in idxs) / cnt
        ob = sum(outcomes[i] for i in idxs) / cnt
        ece += (cnt / n) * abs(mp - ob)
        bins_out.append({"bin_low": lo, "bin_high": hi, "count": cnt, "mean_pred": round(mp, 4), "obs_rate": round(ob, 4)})
    return ece, bins_out


def binary_sharpness(preds: list[float]) -> float:
    """Mean absolute distance from 0.50 (0 = maximally hedged, 0.50 = maximally sharp)."""
    if not preds:
        return 0.0
    return sum(abs(p - 0.5) for p in preds) / len(preds)


def numeric_cdf_score(
    cdf: list[float],
    true_val: float,
    lower_bound: float,
    upper_bound: float,
    zero_point: float | None,
    open_lower: bool,
    open_upper: bool,
) -> dict[str, float]:
    """Compute Metaculus-style normalized CDF Log Score, CRPS (u-space), and 90%/50% coverage."""
    n = len(cdf)
    m = n - 1  # inbound_outcome_count
    u_true = nominal_to_cdf_location(true_val, lower_bound, upper_bound, zero_point)

    # Exact official Metaculus Continuous Baseline Score (verified in docs/template_notes.json):
    # baseline = 0.05 on open outside tail buckets, else (1 - 0.05 * open_bounds_count) / inbound_count
    # score = 100 * ln(pmf[b] / baseline) / 2
    open_bounds_count = (1 if open_lower else 0) + (1 if open_upper else 0)
    inbound_baseline = (1.0 - 0.05 * open_bounds_count) / max(1, m)
    if u_true < 0.0:
        bucket_p = max(1e-6, cdf[0]) if open_lower else 1e-6
        baseline_p = 0.05 if open_lower else inbound_baseline
    elif u_true > 1.0:
        bucket_p = max(1e-6, 1.0 - cdf[-1]) if open_upper else 1e-6
        baseline_p = 0.05 if open_upper else inbound_baseline
    else:
        idx = min(m - 1, max(0, int(u_true * m)))
        bucket_p = max(1e-6, cdf[idx + 1] - cdf[idx])
        baseline_p = inbound_baseline

    norm_baseline = 100.0 * math.log(bucket_p / baseline_p) / 2.0
    log_density = math.log(bucket_p / baseline_p)

    # Exact discrete-grid CRPS in normalized u-space (lower is better; strictly proper!)
    crps_sum = 0.0
    for j, fval in enumerate(cdf):
        u_j = j / m
        ind = 1.0 if u_j >= u_true else 0.0
        crps_sum += (fval - ind) ** 2
    crps = crps_sum / n

    def quantile_u(q: float) -> float:
        if q < cdf[0]:
            return -0.5  # strictly below lower bound
        if q > cdf[-1]:
            return 1.5   # strictly above upper bound
        for i in range(m):
            if cdf[i] <= q <= cdf[i + 1]:
                denom = cdf[i + 1] - cdf[i]
                if denom <= 1e-12:
                    return i / m
                return (i + (q - cdf[i]) / denom) / m
        return 1.0

    cov90 = 1.0 if quantile_u(0.05) <= u_true <= quantile_u(0.95) else 0.0
    cov50 = 1.0 if quantile_u(0.25) <= u_true <= quantile_u(0.75) else 0.0

    return {
        "baseline_score": norm_baseline,
        "log_density_nats": log_density,
        "crps": crps,
        "cov90": cov90,
        "cov50": cov50,
    }


def mc_scores(probs: dict[str, float], options: list[str], winner: str) -> dict[str, float]:
    k = len(options)
    brier = sum((probs[opt] - (1.0 if opt == winner else 0.0)) ** 2 for opt in options)
    p_win = max(1e-6, probs[winner])
    log_loss = -math.log(p_win)
    # Unified baseline score: 0 at uniform (1/K), +100 at certainty right (matches binary K=2!)
    baseline = 100.0 * math.log(p_win * k) / math.log(k)
    return {"brier": brier, "log_loss": log_loss, "baseline_score": baseline}


# ---------------------------- Strategy Evaluators ----------------------------

STRATEGIES = ("base_rate", "raw_single", "naive_avg", "upgraded_bot", "upgraded_bot_base_cdf")


def question_from_fixture(q: dict[str, Any]) -> Question:
    """Build the same `Question` object the live bot works on."""
    sc = q["scaling"]
    return Question(
        question_id=int(q["question_id"]),
        post_id=int(q["post_id"]),
        title=q["title"],
        question_type=q["type"],
        lower_bound=sc["range_min"],
        upper_bound=sc["range_max"],
        open_lower_bound=q["open_lower_bound"],
        open_upper_bound=q["open_upper_bound"],
        zero_point=sc["zero_point"],
        inbound_outcome_count=q.get("inbound_outcome_count"),
    )


def build_raw_cdf_for_percentiles(question: Question, pcts: dict[str, float]) -> list[float]:
    return build_question_cdf(question, {float(k): float(v) for k, v in pcts.items()})


def evaluate_dataset(
    questions: list[dict[str, Any]],
    params: CalibrationParams,
    draw_override_fn: Any | None = None,
) -> dict[str, Any]:
    """Score every strategy on identical fixtures and draws.

    `upgraded_bot` is the live bot when models give no numeric outside view.
    `upgraded_bot_base_cdf` is the live bot when every model supplies `base_rate_percentiles`;
    the fixture's synthetic base rate stands in for them. They differ only on numeric/discrete.
    """
    strategies = STRATEGIES
    per_question: list[dict[str, Any]] = []

    for q in questions:
        qtype = q["type"]
        h_days = float(q["horizon_days"])
        draws = draw_override_fn(q) if draw_override_fn else q["model_draws"]
        row: dict[str, Any] = {
            "id": q["id"],
            "type": qtype,
            "domain": q["domain"],
            "split": q["split"],
            "title": q["title"],
            "horizon_days": h_days,
            "scores": {},
            "details": {},
        }

        if qtype == "binary":
            y = int(q["true_resolution"])
            row["outcome_label"] = "YES" if y == 1 else "NO"
            br = float(q["base_rate"])
            m_probs = [float(d["probability"]) for d in draws]

            preds = {
                "base_rate": clamp_binary_probability(br),
                "raw_single": clamp_binary_probability(m_probs[0]),
                "naive_avg": clamp_binary_probability(sum(m_probs) / len(m_probs)),
                "upgraded_bot": calibrate_binary(m_probs, base_rate=br, horizon_days=h_days, params=params)["probability"],
            }
            preds["upgraded_bot_base_cdf"] = preds["upgraded_bot"]
            for st in strategies:
                p = preds[st]
                row["scores"][st] = binary_baseline_score(p, y)
                row["details"][st] = {
                    "pred": round(p, 5),
                    "y": y,
                    "brier": binary_brier(p, y),
                    "log_loss": binary_log_loss(p, y),
                    "baseline_score": binary_baseline_score(p, y),
                }

        elif qtype in ("numeric", "discrete"):
            y_val = float(q["true_resolution"])
            sc = q["scaling"]
            row["outcome_label"] = str(round(y_val, 3))

            question = question_from_fixture(q)
            base_cdf = build_raw_cdf_for_percentiles(question, q["base_rate"]["percentiles"])
            model_cdfs = [build_raw_cdf_for_percentiles(question, d["percentiles"]) for d in draws]
            naive_avg_raw = [sum(c[j] for c in model_cdfs) / len(model_cdfs) for j in range(len(base_cdf))]
            naive_avg_cdf = standardize_cdf(
                naive_avg_raw,
                open_lower_bound=q["open_lower_bound"],
                open_upper_bound=q["open_upper_bound"],
            )
            bot_cdf, bot_cdf_with_base = (
                pool_numeric_forecast(
                    question, model_cdfs, base_rate_cdfs=base_cdfs, horizon_days=h_days, params=params
                )["continuous_cdf"]
                for base_cdfs in ((), (base_cdf,))
            )

            cdfs = {
                "base_rate": base_cdf,
                "raw_single": model_cdfs[0],
                "naive_avg": naive_avg_cdf,
                "upgraded_bot": bot_cdf,
                "upgraded_bot_base_cdf": bot_cdf_with_base,
            }
            for st in strategies:
                met = numeric_cdf_score(
                    cdfs[st],
                    y_val,
                    sc["range_min"],
                    sc["range_max"],
                    sc["zero_point"],
                    q["open_lower_bound"],
                    q["open_upper_bound"],
                )
                row["scores"][st] = met["baseline_score"]
                row["details"][st] = met

        elif qtype == "multiple_choice":
            opts = list(q["options"])
            winner = str(q["true_resolution"])
            row["outcome_label"] = winner
            br_mc = normalize_multiple_choice(q["base_rate"]["probabilities"], options=opts)
            m_mcs = [normalize_multiple_choice(d["probabilities"], options=opts) for d in draws]
            naive_avg_mc = normalize_multiple_choice(
                {opt: sum(d[opt] for d in m_mcs) / len(m_mcs) for opt in opts},
                options=opts,
            )
            bot_mc = calibrate_multiple_choice(
                model_distributions=m_mcs,
                options=opts,
                base_rate=br_mc,
                horizon_days=h_days,
                params=params,
            )["option_probabilities"]

            dists = {
                "base_rate": br_mc,
                "raw_single": m_mcs[0],
                "naive_avg": naive_avg_mc,
                "upgraded_bot": bot_mc,
                "upgraded_bot_base_cdf": bot_mc,
            }
            for st in strategies:
                met = mc_scores(dists[st], opts, winner)
                row["scores"][st] = met["baseline_score"]
                row["details"][st] = met

        per_question.append(row)

    def summarize_split(subset: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        bins = [r for r in subset if r["type"] == "binary"]
        nums = [r for r in subset if r["type"] in ("numeric", "discrete")]
        mcs = [r for r in subset if r["type"] == "multiple_choice"]
        for st in strategies:
            b_preds = [r["details"][st]["pred"] for r in bins]
            b_outs = [r["details"][st]["y"] for r in bins]
            ece, _ = expected_calibration_error(b_preds, b_outs, n_bins=10)
            out[st] = {
                "binary_baseline_score": round(statistics.fmean(r["details"][st]["baseline_score"] for r in bins), 3) if bins else None,
                "binary_brier": round(statistics.fmean(r["details"][st]["brier"] for r in bins), 5) if bins else None,
                "binary_log_loss": round(statistics.fmean(r["details"][st]["log_loss"] for r in bins), 5) if bins else None,
                "binary_ece": round(ece, 5) if bins else None,
                "binary_sharpness": round(binary_sharpness(b_preds), 5) if bins else None,
                "num_disc_log_score": round(statistics.fmean(r["details"][st]["baseline_score"] for r in nums), 3) if nums else None,
                "num_disc_log_nats": round(statistics.fmean(r["details"][st]["log_density_nats"] for r in nums), 4) if nums else None,
                "num_disc_crps": round(statistics.fmean(r["details"][st]["crps"] for r in nums), 5) if nums else None,
                "num_disc_cov90": round(statistics.fmean(r["details"][st]["cov90"] for r in nums), 4) if nums else None,
                "num_disc_cov50": round(statistics.fmean(r["details"][st]["cov50"] for r in nums), 4) if nums else None,
                "mc_baseline_score": round(statistics.fmean(r["details"][st]["baseline_score"] for r in mcs), 3) if mcs else None,
                "mc_brier": round(statistics.fmean(r["details"][st]["brier"] for r in mcs), 5) if mcs else None,
                "mc_log_loss": round(statistics.fmean(r["details"][st]["log_loss"] for r in mcs), 5) if mcs else None,
                "overall_baseline_score": round(statistics.fmean(r["scores"][st] for r in subset), 3) if subset else None,
            }
        return out

    # Calibration curve bins across all binary questions
    cal_curves: dict[str, list[dict[str, Any]]] = {}
    bins_all = [r for r in per_question if r["type"] == "binary"]
    for st in strategies:
        _, cbins = expected_calibration_error(
            [r["details"][st]["pred"] for r in bins_all],
            [r["details"][st]["y"] for r in bins_all],
            n_bins=10,
        )
        cal_curves[st] = cbins

    return {
        "summaries": {
            "all": summarize_split(per_question),
            "train": summarize_split([r for r in per_question if r["split"] == "train"]),
            "test": summarize_split([r for r in per_question if r["split"] == "test"]),
        },
        "calibration_curves": cal_curves,
        "per_question": [
            {
                "id": r["id"],
                "type": r["type"],
                "domain": r["domain"],
                "split": r["split"],
                "title": r["title"],
                "horizon_days": r["horizon_days"],
                "outcome_label": r["outcome_label"],
                "scores": {k: round(v, 3) for k, v in r["scores"].items()},
            }
            for r in per_question
        ],
    }


def make_regime_override(binary_slope_mult: float, numeric_spread_mult: float):
    """Transform existing raw draws relative to base rate/median to stress-test miscalibration regimes."""
    def _override(q: dict[str, Any]) -> list[dict[str, Any]]:
        if q["type"] == "binary":
            br_l = logit(float(q["base_rate"]))
            out = []
            for d in q["model_draws"]:
                p = float(d["probability"])
                new_l = br_l + binary_slope_mult * (logit(p) - br_l)
                out.append({**d, "probability": round(max(0.002, min(0.998, sigmoid(new_l))), 4)})
            return out
        if q["type"] in ("numeric", "discrete"):
            sc = q["scaling"]
            rmin, rmax, zp = sc["range_min"], sc["range_max"], sc["zero_point"]
            open_l, open_u = q["open_lower_bound"], q["open_upper_bound"]
            out = []
            for d in q["model_draws"]:
                pcts = d["percentiles"]
                med = float(pcts["50"])
                new_pcts: dict[str, float] = {}
                prev = -math.inf
                for k, v in pcts.items():
                    if zp is None:
                        val = med + numeric_spread_mult * (float(v) - med)
                    else:
                        u_m = nominal_to_cdf_location(med, rmin, rmax, zp)
                        u_v = nominal_to_cdf_location(float(v), rmin, rmax, zp)
                        u_new = u_m + numeric_spread_mult * (u_v - u_m)
                        ratio = (rmax - zp) / (rmin - zp)
                        val = zp + (rmin - zp) * (ratio ** max(-2.5, min(2.5, u_new)))
                    if not open_l:
                        val = max(rmin, val)
                    if not open_u:
                        val = min(rmax, val)
                    if q["type"] == "discrete":
                        val = float(round(val))
                        if val < prev:
                            val = prev
                    else:
                        if val <= prev:
                            val = prev + max(1e-4, abs(rmax - rmin) * 0.0005)
                            if not open_u and val > rmax:
                                val = rmax
                    prev = val
                    new_pcts[k] = round(val, 4)
                out.append({**d, "percentiles": new_pcts})
            return out
        return q["model_draws"]
    return _override


def run_sensitivity_sweep(questions: list[dict[str, Any]]) -> dict[str, Any]:
    d_values = [0.60, 0.70, 0.80, 0.90, 1.00, 1.10, 1.25]
    alpha_values = [0.15, 0.25, 0.35, 0.45]
    bins_train = [q for q in questions if q["type"] == "binary" and q["split"] == "train"]
    bins_test = [q for q in questions if q["type"] == "binary" and q["split"] == "test"]
    grid: list[dict[str, float]] = []

    best_train = {"score": -1e9, "d": 1.0, "alpha": 0.25}
    for alpha in alpha_values:
        for d in d_values:
            p = CalibrationParams(extremize_d=d, base_rate_alpha=alpha)
            tr_scores = []
            te_scores = []
            for q in bins_train:
                m_probs = [float(x["probability"]) for x in q["model_draws"]]
                pred = calibrate_binary(m_probs, base_rate=float(q["base_rate"]), horizon_days=float(q["horizon_days"]), params=p)["probability"]
                tr_scores.append(binary_baseline_score(pred, int(q["true_resolution"])))
            for q in bins_test:
                m_probs = [float(x["probability"]) for x in q["model_draws"]]
                pred = calibrate_binary(m_probs, base_rate=float(q["base_rate"]), horizon_days=float(q["horizon_days"]), params=p)["probability"]
                te_scores.append(binary_baseline_score(pred, int(q["true_resolution"])))
            tr_mean = statistics.fmean(tr_scores)
            te_mean = statistics.fmean(te_scores)
            grid.append({
                "d": d,
                "alpha": alpha,
                "train_binary_baseline": round(tr_mean, 3),
                "test_binary_baseline": round(te_mean, 3),
            })
            if tr_mean > best_train["score"]:
                best_train = {"score": tr_mean, "d": d, "alpha": alpha}

    return {
        "d_values": d_values,
        "alpha_values": alpha_values,
        "best_on_train": {
            "d": best_train["d"],
            "alpha": best_train["alpha"],
            "train_binary_baseline": round(best_train["score"], 3),
        },
        "grid": grid,
    }


def write_markdown_report(results: dict[str, Any]) -> None:
    s_all = results["summaries"]["all"]
    s_train = results["summaries"]["train"]
    s_test = results["summaries"]["test"]
    s_tuned = results["tuned_params_comparison"]["all"]

    lines = [
        "# FutureEval Bot — Offline Backtest Report",
        "",
        f"> **Generated:** `{results['generated_at']}` | **Network Guard:** `HARD-BLOCKED ({results['network_blocked']})` | **API Spend:** `$0.00` (0 external calls)",
        "",
        f"> **Dataset Disclaimer:** {results['disclaimer']}",
        "",
        "## 1. Headline Strategy Comparison (All 48 Questions — Bot Production Defaults)",
        "",
        f"Active production defaults from `src/futureeval_bot/calibration.py`: `extremize_d={results['active_params']['extremize_d']}`, `base_rate_alpha={results['active_params']['base_rate_alpha']}`, `cdf_base_tail_mix={results['active_params']['cdf_base_tail_mix']}`, `mc_temperature_d={results['active_params']['mc_temperature_d']}`.",
        "",
        "| Strategy | Binary Baseline ↑ | Binary Brier ↓ | Binary LogLoss ↓ | Binary ECE ↓ | Num+Disc Log ↑ | Num+Disc CRPS ↓ | 90% Cov (target 90%) | MC Baseline ↑ | MC Brier ↓ | Overall Baseline ↑ |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    labels = [
        ("base_rate", "Base-Rate Only"),
        ("raw_single", "Single Raw Uncalibrated LLM"),
        ("naive_avg", "Naive Simple Avg Ensemble"),
        ("upgraded_bot", "**Upgraded FutureEval Bot** (live path, no numeric base rate)"),
        ("upgraded_bot_base_cdf", "Upgraded Bot + numeric base-rate CDF (synthetic stand-in)"),
    ]
    for key, label in labels:
        m = s_all[key]
        lines.append(
            f"| {label} | {m['binary_baseline_score']:+.2f} | {m['binary_brier']:.4f} | "
            f"{m['binary_log_loss']:.4f} | {m['binary_ece']:.4f} | {m['num_disc_log_score']:+.2f} | "
            f"{m['num_disc_crps']:.4f} | {m['num_disc_cov90']*100:.1f}% | {m['mc_baseline_score']:+.2f} | "
            f"{m['mc_brier']:.4f} | **{m['overall_baseline_score']:+.2f}** |"
        )

    lines.extend([
        "",
        "> **Numeric/discrete paths:** both bot rows run the same `ensemble.pool_numeric_forecast` code as the live bot. "
        "The headline row has no numeric base rate, which is what the live bot does when models omit `base_rate_percentiles`. "
        "The last row adds a base-rate CDF taken from the synthetic fixture, **not** from any model, so read it as a "
        "what-if and not as expected live performance. All later sections use the headline row.",
        "",
        "## 2. Out-of-Sample Split Check (Train 24 vs Held-Out Test 24 — Production Defaults)",
        "",
        "| Split | Base-Rate Only | Single Raw LLM | Naive Simple Avg | Upgraded Bot | Bot Δ vs Naive Avg | Bot Δ vs Raw LLM |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| **Train (n=24)** | {s_train['base_rate']['overall_baseline_score']:+.2f} | {s_train['raw_single']['overall_baseline_score']:+.2f} | {s_train['naive_avg']['overall_baseline_score']:+.2f} | **{s_train['upgraded_bot']['overall_baseline_score']:+.2f}** | {s_train['upgraded_bot']['overall_baseline_score']-s_train['naive_avg']['overall_baseline_score']:+.2f} | {s_train['upgraded_bot']['overall_baseline_score']-s_train['raw_single']['overall_baseline_score']:+.2f} |",
        f"| **Held-Out Test (n=24)** | {s_test['base_rate']['overall_baseline_score']:+.2f} | {s_test['raw_single']['overall_baseline_score']:+.2f} | {s_test['naive_avg']['overall_baseline_score']:+.2f} | **{s_test['upgraded_bot']['overall_baseline_score']:+.2f}** | {s_test['upgraded_bot']['overall_baseline_score']-s_test['naive_avg']['overall_baseline_score']:+.2f} | {s_test['upgraded_bot']['overall_baseline_score']-s_test['raw_single']['overall_baseline_score']:+.2f} |",
        "",
        "## 3. Sensitivity Sweep Diagnostic (Avoiding Small-Sample Overfitting)",
        "",
        f"Grid search over `d in {results['sensitivity_sweep']['d_values']}` × `alpha in {results['sensitivity_sweep']['alpha_values']}` (selecting best solely on the `n=12` binary train split):",
        "",
        f"- **Production defaults (`d={results['active_params']['extremize_d']}`, `alpha={results['active_params']['base_rate_alpha']}`):** Binary Baseline `{s_all['upgraded_bot']['binary_baseline_score']:+.2f}`, Binary ECE `{s_all['upgraded_bot']['binary_ece']:.4f}`, Num+Disc Log `{s_all['upgraded_bot']['num_disc_log_score']:+.2f}`, Overall `{s_all['upgraded_bot']['overall_baseline_score']:+.2f}`.",
        f"- **Train-grid-picked (`d={results['sensitivity_sweep']['best_on_train']['d']}`, `alpha={results['sensitivity_sweep']['best_on_train']['alpha']}`):** Binary Baseline `{s_tuned['upgraded_bot']['binary_baseline_score']:+.2f}`, Binary ECE `{s_tuned['upgraded_bot']['binary_ece']:.4f}`, Num+Disc Log `{s_tuned['upgraded_bot']['num_disc_log_score']:+.2f}`, Overall `{s_tuned['upgraded_bot']['overall_baseline_score']:+.2f}`.",
        "",
        "> Note: Grid-tuning `alpha` on `n=12` binary train flips can over-anchor to train sampling noise; keeping `d` conservative near `0.90–1.05` and `alpha` moderate near `0.25` matches the empirical Metaculus Summer 2026 bot survey finding (`extremizing r = -0.26` negative correlation when naively applied).",
        "",
        "## 4. Stress-Test Regimes",
        "",
        "| Regime | Raw LLM Baseline ↑ | Naive Avg Baseline ↑ | Upgraded Bot Baseline ↑ | Gain vs Raw LLM | Gain vs Naive Avg |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in results["regimes"]:
        lines.append(
            f"| **{r['label']}** | {r['raw_single_baseline']:+.2f} | {r['naive_avg_baseline']:+.2f} | "
            f"**{r['upgraded_bot_baseline']:+.2f}** | {r['upgraded_bot_baseline']-r['raw_single_baseline']:+.2f} | "
            f"{r['upgraded_bot_baseline']-r['naive_avg_baseline']:+.2f} |"
        )

    lines.extend([
        "",
        "## 5. Exact Scoring Definitions (Verified vs `docs/template_notes.json`)",
        "",
        "- **Binary Baseline Score:** Exact Metaculus formula `100 * (log2(p_outcome) + 1)` (`= 100 * (ln(p_outcome) - ln(0.5)) / ln(2)`).",
        "- **Numeric / Discrete Baseline Score:** Exact Metaculus formula `100 * ln(pmf[b] / baseline) / 2`, where `baseline = 0.05` on open outside buckets and `(1 - 0.05 * open_bounds_count) / (len(cdf) - 1)` inside bounds.",
        "- **CRPS:** Proper Continuous Ranked Probability Score evaluated on the normalized `[0, 1]` CDF grid (lower is better).",
        "- **Multiple-Choice Baseline Score:** Unified proper score `100 * ln(p_winner * K) / ln(K)` (0 at uniform `1/K`, +100 at certainty right; matches binary `K=2`).",
        "- **Expected Calibration Error (ECE):** 10 equal-width probability bins across all binary questions.",
        "",
        "## 6. Interactive Dashboard",
        "",
        "Open `reports/backtest_dashboard.html` for interactive dark-theme charts, train/test toggle, reliability diagram, sensitivity sweep curves, and searchable per-question score explorer.",
        "",
    ])
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    network_blocked = install_network_block()
    if not network_blocked:
        raise RuntimeError("Failed to verify hard network block!")

    try:
        dataset = json.loads(DATA_PATH.read_text(encoding="utf-8"))
        questions = dataset["questions"]

        # 1. Primary benchmark uses the bot's real production defaults (zero overfitting!)
        active_params = CalibrationParams()
        main_eval = evaluate_dataset(questions, active_params)

        # 2. Sensitivity sweep (d below & above 1.0, alpha sweep; train-selected diagnostic)
        sweep = run_sensitivity_sweep(questions)
        best_d = sweep["best_on_train"]["d"]
        best_alpha = sweep["best_on_train"]["alpha"]
        tuned_params = CalibrationParams(
            extremize_d=best_d,
            base_rate_alpha=best_alpha,
            cdf_base_tail_mix=active_params.cdf_base_tail_mix,
            cdf_disagreement_tail_boost=active_params.cdf_disagreement_tail_boost,
            cdf_horizon_tail_boost=active_params.cdf_horizon_tail_boost,
            mc_temperature_d=active_params.mc_temperature_d,
            mc_base_rate_alpha=active_params.mc_base_rate_alpha,
        )
        tuned_eval = evaluate_dataset(questions, tuned_params)

        # 3. Run 3 Stress-Test Regimes with production defaults
        regimes_spec = [
            ("Standard Empirical LLM", "Correlated draws, ~1.4x logit overconfidence, ~0.61x numeric spread.", 1.0, 1.0),
            ("Severe Overconfidence", "Heavy overconfidence (~1.9x logit shift vs base) and sharp ~0.48x CDF spread.", 1.35, 0.78),
            ("Already Well-Calibrated", "Mild ~1.0x logit scale and ~1.5x wider numeric CDFs (near truth).", 0.72, 1.55),
        ]
        regimes = []
        for label, desc, b_mult, n_mult in regimes_spec:
            res_r = evaluate_dataset(questions, active_params, draw_override_fn=make_regime_override(b_mult, n_mult))
            sr = res_r["summaries"]["all"]
            regimes.append({
                "label": label,
                "description": desc,
                "raw_single_baseline": sr["raw_single"]["overall_baseline_score"],
                "naive_avg_baseline": sr["naive_avg"]["overall_baseline_score"],
                "upgraded_bot_baseline": sr["upgraded_bot"]["overall_baseline_score"],
            })

        RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "dataset_name": dataset["dataset_name"],
            "disclaimer": dataset["disclaimer"],
            "counts": dataset["counts"],
            "network_blocked": network_blocked,
            "active_params": {
                "extremize_d": active_params.extremize_d,
                "base_rate_alpha": active_params.base_rate_alpha,
                "cdf_base_tail_mix": active_params.cdf_base_tail_mix,
                "mc_temperature_d": active_params.mc_temperature_d,
            },
            "tuned_params_comparison": tuned_eval["summaries"],
            "summaries": main_eval["summaries"],
            "calibration_curves": main_eval["calibration_curves"],
            "sensitivity_sweep": sweep,
            "regimes": regimes,
            "per_question": main_eval["per_question"],
        }
        RESULTS_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        write_markdown_report(payload)

        sa = main_eval["summaries"]["all"]
        st = main_eval["summaries"]["test"]
        str_ = main_eval["summaries"]["train"]
        print(f"NETWORK_BLOCKED={network_blocked}")
        print(f"PROD_DEFAULTS: d={active_params.extremize_d}, alpha={active_params.base_rate_alpha}")
        print(f"TRAIN_GRID_BEST: d={best_d}, alpha={best_alpha}")
        print("ALL_OVERALL:", {k: v["overall_baseline_score"] for k, v in sa.items()})
        print("TRAIN_OVERALL:", {k: v["overall_baseline_score"] for k, v in str_.items()})
        print("TEST_OVERALL:", {k: v["overall_baseline_score"] for k, v in st.items()})
        print("ALL_BINARY_BASELINE:", {k: v["binary_baseline_score"] for k, v in sa.items()})
        print("ALL_BINARY_BRIER:", {k: v["binary_brier"] for k, v in sa.items()})
        print("ALL_BINARY_LOGLOSS:", {k: v["binary_log_loss"] for k, v in sa.items()})
        print("ALL_BINARY_ECE:", {k: v["binary_ece"] for k, v in sa.items()})
        print("ALL_NUM_METACULUS_LOG:", {k: v["num_disc_log_score"] for k, v in sa.items()})
        print("ALL_NUM_COV90:", {k: v["num_disc_cov90"] for k, v in sa.items()})
        print("ALL_NUM_COV50:", {k: v["num_disc_cov50"] for k, v in sa.items()})
        print("ALL_NUM_CRPS:", {k: v["num_disc_crps"] for k, v in sa.items()})
        print("ALL_MC_BASELINE:", {k: v["mc_baseline_score"] for k, v in sa.items()})
        print("ALL_MC_BRIER:", {k: v["mc_brier"] for k, v in sa.items()})
        print("REGIMES:", regimes)
        print(f"Wrote {RESULTS_JSON} and {REPORT_MD}")
    finally:
        remove_network_block()


if __name__ == "__main__":
    main()
