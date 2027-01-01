"""Statistical calibration, pooling, extremizing, tail-widening, and hysteresis.

Implements:
1. Outside-view base-rate Bayesian log-odds updating (`alpha` shrinkage weight)
2. Robust trimmed log-odds opinion pooling across heterogeneous model ensembles
3. Disagreement-aware Baron-Mellers-Tetlock / Neyman-Pearson extremizing (`d` factor)
   - Supports `d < 1.0` (temperature damping for overconfident raw LLMs) and
     `d > 1.0` (extremizing for diverse well-calibrated ensembles)
   - Automatically dampens `d` toward safe levels when inter-model spread is high
4. Horizon damping (shrinks extreme log-odds gently toward prior on long horizons)
5. Linear CDF opinion pooling + dispersion-aware Student-t heavy-tail mixing
6. Geometric opinion pooling for multiple-choice questions
7. Forecast-update hysteresis to suppress noisy re-forecast churn
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, replace
from typing import Mapping, Sequence

from .distributions import (
    BINARY_MAX_PROB,
    BINARY_MIN_PROB,
    MC_MAX_PROB,
    MC_MIN_PROB,
    MIN_CDF_STEP,
    OPEN_BOUND_MIN_MASS,
    apply_tail_widening,
    clamp_binary_probability,
    get_max_pmf_value,
    normalize_multiple_choice,
    standardize_cdf,
    validate_cdf,
)


def logit(p: float) -> float:
    """Numerically safe log-odds transform."""
    cp = clamp_binary_probability(p, min_prob=1e-6, max_prob=1.0 - 1e-6)
    return math.log(cp / (1.0 - cp))


def sigmoid(z: float) -> float:
    """Overflow-safe logistic sigmoid."""
    if z >= 0.0:
        ez = math.exp(-min(z, 60.0))
        return 1.0 / (1.0 + ez)
    ez = math.exp(max(z, -60.0))
    return ez / (1.0 + ez)


@dataclass(frozen=True)
class CalibrationParams:
    """Tunable hyperparameters for the calibrated forecasting pipeline."""

    # Base-rate anchor shrinkage weight (0 = ignore base rate, 1 = pure base rate)
    base_rate_alpha: float = 0.25
    # Additional horizon-driven prior weight when question closes far out
    horizon_base_rate_boost: float = 0.15
    horizon_scale_days: float = 180.0
    horizon_neutral_days: float = 14.0

    # Extremizing / temperature factor `d` in log-odds space
    # d > 1.0 extremizes agreeing ensembles; d < 1.0 shrinks overconfident LLMs.
    # Default 0.95 reflects Summer 2026 FutureEval empirical survey (naive extremizing r = -0.26).
    extremize_d: float = 0.95
    # Inter-model log-odds std at which extremizing boost drops by 50%
    disagreement_scale: float = 0.85
    # Blend between trimmed mean and median log-odds (0 = pure mean, 1 = pure median)
    median_blend: float = 0.30
    # Pool blend between log-odds (geometric) and linear probability average
    linear_pool_weight: float = 0.15

    # Binary bounds
    binary_min_prob: float = BINARY_MIN_PROB
    binary_max_prob: float = BINARY_MAX_PROB
    # Anchor binary temperature shrinkage (d < 1.0) toward base_rate when known
    anchor_base_rate_when_shrinking: bool = True

    # Numeric/Discrete CDF dispersion-aware heavy-tail mixing & floor guardrails
    cdf_base_tail_mix: float = 0.12
    cdf_disagreement_tail_boost: float = 0.18
    cdf_horizon_tail_boost: float = 0.08
    cdf_tail_scale_multiplier: float = 1.75
    cdf_student_df: float = 4.0
    cdf_min_tail_mass: float = OPEN_BOUND_MIN_MASS
    cdf_min_bucket_prob: float = MIN_CDF_STEP

    # Multiple-choice calibration
    mc_temperature_d: float = 0.90
    mc_base_rate_alpha: float = 0.20
    mc_dirichlet_alpha: float = 0.0
    mc_min_prob: float = MC_MIN_PROB
    mc_max_prob: float = MC_MAX_PROB

    # Update hysteresis thresholds
    min_update_delta_binary: float = 0.025
    min_update_delta_mc: float = 0.04
    min_update_delta_cdf: float = 0.03
    urgent_reforecast_hours: float = 48.0

    def __post_init__(self) -> None:
        for name in (
            "base_rate_alpha",
            "horizon_base_rate_boost",
            "extremize_d",
            "binary_min_prob",
            "binary_max_prob",
            "cdf_min_tail_mass",
            "cdf_min_bucket_prob",
            "mc_dirichlet_alpha",
            "mc_min_prob",
            "mc_max_prob",
        ):
            val = getattr(self, name)
            if isinstance(val, bool) or not math.isfinite(float(val)):
                raise ValueError(f"CalibrationParams.{name} must be finite, got {val!r}")
        if not (0.0 < self.binary_min_prob < self.binary_max_prob < 1.0):
            raise ValueError("binary_min_prob and binary_max_prob must satisfy 0 < min < max < 1")
        if not (0.0 < self.mc_min_prob < self.mc_max_prob < 1.0):
            raise ValueError("mc_min_prob and mc_max_prob must satisfy 0 < min < max < 1")
        if not (0.0 <= self.mc_dirichlet_alpha < 1.0):
            raise ValueError("mc_dirichlet_alpha must be in [0.0, 1.0)")
        if self.cdf_min_tail_mass <= 0.0 or self.cdf_min_tail_mass >= 0.25:
            raise ValueError("cdf_min_tail_mass must be in (0.0, 0.25)")
        if self.cdf_min_bucket_prob <= 0.0:
            raise ValueError("cdf_min_bucket_prob must be > 0")

    @classmethod
    def spring_2027(cls, **overrides: object) -> "CalibrationParams":
        """Spring 2027 calibration profile with tighter binary bounds, tail floors, and MC smoothing."""
        base = cls(
            binary_min_prob=0.01,
            binary_max_prob=0.99,
            anchor_base_rate_when_shrinking=True,
            cdf_min_tail_mass=0.01,
            cdf_min_bucket_prob=1e-4,
            mc_dirichlet_alpha=0.02,
        )
        return replace(base, **overrides) if overrides else base

    @classmethod
    def from_profile(cls, profile: str = "legacy", **overrides: object) -> "CalibrationParams":
        prof = (profile or "legacy").strip().lower()
        if prof == "spring_2027":
            return cls.spring_2027(**overrides)
        if prof == "legacy":
            base = cls()
            return replace(base, **overrides) if overrides else base
        raise ValueError(f"Unknown calibration profile: {profile!r}")


def effective_base_rate_alpha(
    base_alpha: float,
    horizon_days: float | None,
    params: CalibrationParams,
) -> float:
    """Increase base-rate anchor modestly on longer-horizon questions."""
    alpha = max(0.0, min(0.95, base_alpha))
    if horizon_days is None or horizon_days <= params.horizon_neutral_days:
        return alpha
    excess = horizon_days - params.horizon_neutral_days
    frac = excess / (excess + max(1.0, params.horizon_scale_days))
    return min(0.85, alpha + params.horizon_base_rate_boost * frac)


def effective_extremize_factor(
    d_target: float,
    inter_model_spread: float,
    params: CalibrationParams,
    horizon_days: float | None = None,
) -> float:
    """Compute disagreement- and horizon-aware extremizing/temperature factor."""
    spread_ratio = max(0.0, inter_model_spread) / max(1e-6, params.disagreement_scale)
    damp = 1.0 / (1.0 + spread_ratio * spread_ratio)

    if d_target >= 1.0:
        # High disagreement suppresses extremizing back toward 1.0 (never over-extremize conflict)
        d_eff = 1.0 + (d_target - 1.0) * damp
    else:
        # When already shrinking overconfident predictions (d < 1.0), disagreement shrinks slightly further
        d_eff = d_target * (0.90 + 0.10 * damp)

    if horizon_days is not None and horizon_days > params.horizon_neutral_days:
        excess = horizon_days - params.horizon_neutral_days
        h_frac = excess / (excess + max(1.0, params.horizon_scale_days))
        # Gentle pull toward conservative calibration on long-horizon questions
        d_eff *= 1.0 - 0.12 * h_frac

    return max(0.35, min(2.0, d_eff))


def _weighted_trimmed_log_odds(
    logits: Sequence[float],
    weights: Sequence[float],
    median_blend: float,
) -> float:
    """Robustly combine log-odds values, trimming single-model outliers when n >= 4."""
    pairs = sorted(zip(logits, weights), key=lambda x: x[0])
    if len(pairs) >= 4:
        pairs = pairs[1:-1]
    w_sum = sum(w for _, w in pairs)
    if w_sum <= 0.0:
        w_mean = statistics.fmean(z for z, _ in pairs)
    else:
        w_mean = sum(z * w for z, w in pairs) / w_sum
    med = statistics.median(z for z, _ in pairs)
    b = max(0.0, min(1.0, median_blend))
    return (1.0 - b) * w_mean + b * med


def calibrate_binary(
    model_probabilities: Sequence[float],
    base_rate: float | None = None,
    weights: Sequence[float] | None = None,
    horizon_days: float | None = None,
    params: CalibrationParams | None = None,
) -> dict[str, float]:
    """Pool and calibrate binary model probabilities.

    Returns dict with:
      - `probability`: final calibrated & clamped probability
      - `raw_pool_probability`: uncalibrated average across models
      - `inter_model_spread`: population std dev in log-odds space
      - `effective_d`: disagreement/horizon-adjusted extremizing factor
      - `effective_alpha`: horizon-adjusted base-rate anchor weight
      - `pooled_log_odds`: pre-extremizing pooled log-odds
      - `final_log_odds`: post-calibration log-odds
    """
    if not model_probabilities:
        raise ValueError("model_probabilities cannot be empty")
    cfg = params or CalibrationParams()
    cleaned_probs = [
        clamp_binary_probability(p, cfg.binary_min_prob, cfg.binary_max_prob)
        for p in model_probabilities
    ]
    n = len(cleaned_probs)
    if weights is None:
        w = [1.0 / n] * n
    else:
        if len(weights) != n:
            raise ValueError("weights length must match model_probabilities length")
        w_raw = [max(0.0, float(x)) for x in weights]
        w_tot = sum(w_raw)
        w = [x / w_tot for x in w_raw] if w_tot > 0 else [1.0 / n] * n

    logits = [logit(p) for p in cleaned_probs]
    raw_lin = sum(p * wi for p, wi in zip(cleaned_probs, w))
    spread = statistics.pstdev(logits) if n >= 2 else 0.0

    # Pool in log-odds space + small linear probability pool blend for robustness
    z_geo = _weighted_trimmed_log_odds(logits, w, cfg.median_blend)
    z_lin = logit(raw_lin)
    lw = max(0.0, min(1.0, cfg.linear_pool_weight))
    z_pool = (1.0 - lw) * z_geo + lw * z_lin

    # Outside-view Bayesian log-odds anchor
    alpha_eff = 0.0
    if base_rate is not None:
        br = clamp_binary_probability(base_rate, cfg.binary_min_prob, cfg.binary_max_prob)
        alpha_eff = effective_base_rate_alpha(cfg.base_rate_alpha, horizon_days, cfg)
        z_anchor = logit(br)
        z_updated = (1.0 - alpha_eff) * z_pool + alpha_eff * z_anchor
    else:
        z_updated = z_pool

    # Disagreement- and horizon-aware extremizing / temperature scaling
    # Apply `d_eff` relative to base rate (if known) when extremizing or shrinking (when enabled).
    d_eff = effective_extremize_factor(cfg.extremize_d, spread, cfg, horizon_days=horizon_days)
    anchor_toward_base = (
        base_rate is not None
        and (
            cfg.extremize_d > 1.0
            or (cfg.extremize_d < 1.0 and cfg.anchor_base_rate_when_shrinking)
        )
    )
    if anchor_toward_base:
        z_prior = logit(clamp_binary_probability(base_rate, cfg.binary_min_prob, cfg.binary_max_prob))  # type: ignore[arg-type]
        z_final = z_prior + d_eff * (z_updated - z_prior)
    else:
        z_final = d_eff * z_updated

    p_final = clamp_binary_probability(sigmoid(z_final), cfg.binary_min_prob, cfg.binary_max_prob)
    return {
        "probability": p_final,
        "raw_pool_probability": clamp_binary_probability(raw_lin, cfg.binary_min_prob, cfg.binary_max_prob),
        "inter_model_spread": spread,
        "effective_d": d_eff,
        "effective_alpha": alpha_eff,
        "pooled_log_odds": z_pool,
        "final_log_odds": z_final,
    }


def _js_divergence(distributions: Sequence[Sequence[float]]) -> float:
    """Jensen-Shannon divergence (base-e) measuring disagreement among MC simplex forecasts."""
    n = len(distributions)
    if n < 2:
        return 0.0
    k = len(distributions[0])
    mean_d = [sum(d[j] for d in distributions) / n for j in range(k)]

    def _kl(p: Sequence[float], q: Sequence[float]) -> float:
        acc = 0.0
        for pi, qi in zip(p, q):
            if pi > 1e-12:
                acc += pi * math.log(pi / max(qi, 1e-12))
        return acc

    return sum(_kl(d, mean_d) for d in distributions) / n


def calibrate_multiple_choice(
    model_distributions: Sequence[Mapping[str, float]],
    options: Sequence[str],
    base_rate: Mapping[str, float] | None = None,
    weights: Sequence[float] | None = None,
    horizon_days: float | None = None,
    params: CalibrationParams | None = None,
) -> dict[str, object]:
    """Geometric opinion pool + base-rate anchor + disagreement-aware temperature scaling for MC."""
    if not model_distributions:
        raise ValueError("model_distributions cannot be empty")
    cfg = params or CalibrationParams()
    normed = [
        normalize_multiple_choice(d, options=options, min_prob=cfg.mc_min_prob, max_prob=cfg.mc_max_prob)
        for d in model_distributions
    ]
    n = len(normed)
    if weights is None:
        w = [1.0 / n] * n
    else:
        if len(weights) != n:
            raise ValueError("weights length must match model_distributions length")
        w_raw = [max(0.0, float(x)) for x in weights]
        w_tot = sum(w_raw)
        w = [x / w_tot for x in w_raw] if w_tot > 0 else [1.0 / n] * n

    vecs = [[d[opt] for opt in options] for d in normed]
    raw_pool = {
        opt: sum(d[opt] * wi for d, wi in zip(normed, w))
        for opt in options
    }
    jsd = _js_divergence(vecs)
    # Scale JS divergence (~[0, 0.5]) onto similar magnitude as binary log-odds std
    pseudo_spread = math.sqrt(max(0.0, jsd)) * 2.5

    # Geometric pool in log-probability space
    log_pool: dict[str, float] = {}
    for opt in options:
        log_vals = [math.log(max(d[opt], 1e-9)) for d in normed]
        log_pool[opt] = _weighted_trimmed_log_odds(log_vals, w, cfg.median_blend)

    # Anchor with outside-view base rate if available
    alpha_eff = 0.0
    if base_rate is not None:
        br = normalize_multiple_choice(
            base_rate, options=options, min_prob=cfg.mc_min_prob, max_prob=cfg.mc_max_prob
        )
        alpha_eff = effective_base_rate_alpha(cfg.mc_base_rate_alpha, horizon_days, cfg)
        log_combined = {
            opt: (1.0 - alpha_eff) * log_pool[opt] + alpha_eff * math.log(max(br[opt], 1e-9))
            for opt in options
        }
    else:
        log_combined = log_pool

    d_eff = effective_extremize_factor(cfg.mc_temperature_d, pseudo_spread, cfg, horizon_days=horizon_days)
    scaled = [d_eff * log_combined[opt] for opt in options]
    m = max(scaled)
    exps = [math.exp(max(-60.0, min(60.0, s - m))) for s in scaled]
    s_exp = sum(exps)
    probs_raw = {opt: exps[i] / s_exp for i, opt in enumerate(options)}
    if cfg.mc_dirichlet_alpha > 0.0:
        k = len(options)
        alpha_dir = cfg.mc_dirichlet_alpha
        probs_raw = {
            opt: (1.0 - alpha_dir) * probs_raw[opt] + alpha_dir / k
            for opt in options
        }
    final_probs = normalize_multiple_choice(
        probs_raw, options=options, min_prob=cfg.mc_min_prob, max_prob=cfg.mc_max_prob
    )
    return {
        "option_probabilities": final_probs,
        "raw_pool_options": normalize_multiple_choice(
            raw_pool, options=options, min_prob=cfg.mc_min_prob, max_prob=cfg.mc_max_prob
        ),
        "inter_model_spread": jsd,
        "effective_d": d_eff,
        "effective_alpha": alpha_eff,
    }


def calibrate_numeric_cdf(
    model_cdfs: Sequence[Sequence[float]],
    open_lower_bound: bool,
    open_upper_bound: bool,
    base_rate_cdf: Sequence[float] | None = None,
    weights: Sequence[float] | None = None,
    horizon_days: float | None = None,
    params: CalibrationParams | None = None,
) -> dict[str, object]:
    """Linear-pool numeric CDFs + base-rate mixture + dispersion-aware heavy-tail widening.

    Linear CDF pooling (`F_pool(u) = sum w_i F_i(u)`) preserves epistemic uncertainty
    between models (unlike quantile averaging, which artificially narrows multimodal disagreement).
    """
    if not model_cdfs:
        raise ValueError("model_cdfs cannot be empty")
    cfg = params or CalibrationParams()
    cdf_len = len(model_cdfs[0])
    if cdf_len < 2:
        raise ValueError("CDF must have at least 2 points")
    for idx, c in enumerate(model_cdfs):
        if len(c) != cdf_len:
            raise ValueError(f"Model CDF #{idx} length {len(c)} != {cdf_len}")

    n = len(model_cdfs)
    if weights is None:
        w = [1.0 / n] * n
    else:
        if len(weights) != n:
            raise ValueError("weights length must match model_cdfs length")
        w_raw = [max(0.0, float(x)) for x in weights]
        w_tot = sum(w_raw)
        w = [x / w_tot for x in w_raw] if w_tot > 0 else [1.0 / n] * n

    # Linear CDF opinion pool
    pooled: list[float] = []
    pointwise_stds: list[float] = []
    for j in range(cdf_len):
        col = [float(c[j]) for c in model_cdfs]
        mean_j = sum(v * wi for v, wi in zip(col, w))
        pooled.append(mean_j)
        if n >= 2:
            pointwise_stds.append(statistics.pstdev(col))
    # Average KS/pointwise disagreement across interior CDF grid
    spread = statistics.fmean(pointwise_stds) if pointwise_stds else 0.0

    # Mix with outside-view base-rate CDF if supplied
    alpha_eff = 0.0
    if base_rate_cdf is not None:
        if len(base_rate_cdf) != cdf_len:
            raise ValueError(f"base_rate_cdf length {len(base_rate_cdf)} != {cdf_len}")
        alpha_eff = effective_base_rate_alpha(cfg.base_rate_alpha, horizon_days, cfg)
        pooled = [
            (1.0 - alpha_eff) * pf + alpha_eff * float(bf)
            for pf, bf in zip(pooled, base_rate_cdf)
        ]

    # Dispersion- and horizon-aware Student-t tail widening to protect log score
    h_frac = 0.0
    if horizon_days is not None and horizon_days > params_scale_neutral(cfg):
        excess = horizon_days - cfg.horizon_neutral_days
        h_frac = excess / (excess + max(1.0, cfg.horizon_scale_days))

    tail_mix = min(
        0.50,
        cfg.cdf_base_tail_mix
        + cfg.cdf_disagreement_tail_boost * min(1.0, spread / 0.15)
        + cfg.cdf_horizon_tail_boost * h_frac,
    )
    widened = apply_tail_widening(
        pooled,
        tail_mix_weight=tail_mix,
        scale_multiplier=cfg.cdf_tail_scale_multiplier,
        student_df=cfg.cdf_student_df,
    )
    inbound = cdf_len - 1
    n_open = int(open_lower_bound) + int(open_upper_bound)
    use_custom_floors = (
        cfg.cdf_min_tail_mass > OPEN_BOUND_MIN_MASS + 1e-12
        or cfg.cdf_min_bucket_prob > MIN_CDF_STEP + 1e-12
    )
    floor_fallback = False
    if use_custom_floors:
        eff_open = max(OPEN_BOUND_MIN_MASS, min(0.12, cfg.cdf_min_tail_mass))
        max_pmf_safe = get_max_pmf_value(cdf_len, include_wiggle_room=True) * 0.5
        max_bucket_budget = max(MIN_CDF_STEP, (0.50 - n_open * eff_open) / max(1, inbound))
        eff_step = max(MIN_CDF_STEP, min(cfg.cdf_min_bucket_prob, max_bucket_budget, max_pmf_safe))
        try:
            final_cdf = standardize_cdf(
                widened,
                open_lower_bound=open_lower_bound,
                open_upper_bound=open_upper_bound,
                min_step=eff_step,
                open_bound_mass=eff_open,
                include_cap_wiggle_room=True,
            )
            validate_cdf(
                final_cdf,
                open_lower_bound=open_lower_bound,
                open_upper_bound=open_upper_bound,
                cdf_size=cdf_len,
                min_step=MIN_CDF_STEP,
                open_bound_mass=OPEN_BOUND_MIN_MASS,
            )
        except ValueError:
            floor_fallback = True
            final_cdf = standardize_cdf(
                widened,
                open_lower_bound=open_lower_bound,
                open_upper_bound=open_upper_bound,
                include_cap_wiggle_room=True,
            )
    else:
        final_cdf = standardize_cdf(
            widened,
            open_lower_bound=open_lower_bound,
            open_upper_bound=open_upper_bound,
            include_cap_wiggle_room=True,
        )
    return {
        "continuous_cdf": final_cdf,
        "raw_pool_cdf": pooled,
        "inter_model_spread": spread,
        "effective_alpha": alpha_eff,
        "tail_mix_weight": tail_mix,
        "floor_fallback": floor_fallback,
    }


def params_scale_neutral(cfg: CalibrationParams) -> float:
    return cfg.horizon_neutral_days


def should_update_binary(
    previous_prob: float | None,
    new_prob: float,
    min_delta: float = 0.025,
    hours_to_close: float | None = None,
    urgent_hours: float = 48.0,
) -> bool:
    """Return True if a binary forecast update clears hysteresis or deadline urgency."""
    if previous_prob is None:
        return True
    if hours_to_close is not None and hours_to_close <= urgent_hours:
        return abs(new_prob - previous_prob) >= min_delta * 0.5
    return abs(new_prob - previous_prob) >= min_delta


def should_update_mc(
    previous_probs: Mapping[str, float] | None,
    new_probs: Mapping[str, float],
    min_l1_delta: float = 0.04,
    hours_to_close: float | None = None,
    urgent_hours: float = 48.0,
) -> bool:
    """Return True if total variation / L1 shift in MC probabilities clears hysteresis."""
    if previous_probs is None:
        return True
    l1 = sum(abs(new_probs.get(k, 0.0) - previous_probs.get(k, 0.0)) for k in new_probs)
    thresh = min_l1_delta * 0.5 if (hours_to_close is not None and hours_to_close <= urgent_hours) else min_l1_delta
    return l1 >= thresh


def should_update_cdf(
    previous_cdf: Sequence[float] | None,
    new_cdf: Sequence[float],
    min_ks_delta: float = 0.03,
    hours_to_close: float | None = None,
    urgent_hours: float = 48.0,
) -> bool:
    """Return True if Kolmogorov-Smirnov max vertical shift between CDFs clears hysteresis."""
    if previous_cdf is None or len(previous_cdf) != len(new_cdf):
        return True
    ks = max(abs(a - b) for a, b in zip(previous_cdf, new_cdf))
    thresh = min_ks_delta * 0.5 if (hours_to_close is not None and hours_to_close <= urgent_hours) else min_ks_delta
    return ks >= thresh
