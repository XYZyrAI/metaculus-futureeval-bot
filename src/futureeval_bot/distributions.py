"""Exact probability, PCHIP numeric CDF, log-scaling, discrete, and simplex engines.

Aligned with Metaculus API v2 / `Metaculus/metac-bot-template` specifications:
- Binary probabilities clamped to [0.001, 0.999]
- Continuous numeric CDF: 201 points (discrete: `inbound_outcome_count + 1`)
- Open lower bound: cdf[0] >= 0.001; closed lower bound: cdf[0] == 0.0
- Open upper bound: cdf[-1] <= 0.999; closed upper bound: cdf[-1] == 1.0
- Minimum step between adjacent CDF points: >= 5e-5 (strictly increasing)
- Maximum PMF bucket height: 0.2 * (200 / inbound_outcome_count) (0.95 safety factor)
- Multiple-choice probabilities: valid simplex summing to 1.0 within float tolerance
"""

from __future__ import annotations

import math
from typing import Mapping, Sequence

BINARY_MIN_PROB: float = 0.001
BINARY_MAX_PROB: float = 0.999
MC_MIN_PROB: float = 0.001
MC_MAX_PROB: float = 0.999

DEFAULT_CDF_SIZE: int = 201
DEFAULT_INBOUND_OUTCOME_COUNT: int = DEFAULT_CDF_SIZE - 1
MIN_CDF_STEP: float = 5e-5
OPEN_BOUND_MIN_MASS: float = 0.001
MAX_NUMERIC_PMF_VALUE: float = 0.2

_ROUND_DECIMALS: int = 10


def _ensure_finite(value: float, name: str = "value") -> float:
    fval = float(value)
    if math.isnan(fval) or math.isinf(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return fval


def clamp_binary_probability(
    probability: float,
    min_prob: float = BINARY_MIN_PROB,
    max_prob: float = BINARY_MAX_PROB,
) -> float:
    """Validate finiteness and clamp binary probability to Metaculus bounds."""
    p = _ensure_finite(probability, "probability")
    if min_prob >= max_prob or min_prob <= 0.0 or max_prob >= 1.0:
        raise ValueError(f"Invalid binary bounds [{min_prob}, {max_prob}]")
    return min(max_prob, max(min_prob, p))


def get_max_pmf_value(cdf_size: int, include_wiggle_room: bool = True) -> float:
    """Return Metaculus max single-bucket PMF mass for a given CDF length."""
    if cdf_size < 2:
        raise ValueError(f"cdf_size must be >= 2, got {cdf_size}")
    inbound = cdf_size - 1
    raw_cap = MAX_NUMERIC_PMF_VALUE * (DEFAULT_INBOUND_OUTCOME_COUNT / inbound)
    return raw_cap * 0.95 if include_wiggle_room else raw_cap


def validate_numeric_bounds(
    lower_bound: float,
    upper_bound: float,
    zero_point: float | None = None,
    cdf_size: int = DEFAULT_CDF_SIZE,
) -> tuple[float, float, float | None, int]:
    """Validate numeric/discrete question scaling parameters."""
    lo = _ensure_finite(lower_bound, "lower_bound")
    hi = _ensure_finite(upper_bound, "upper_bound")
    if lo >= hi:
        raise ValueError(f"lower_bound ({lo}) must be strictly less than upper_bound ({hi})")
    zp: float | None = None
    if zero_point is not None:
        zp = _ensure_finite(zero_point, "zero_point")
        if lo <= zp:
            raise ValueError(
                f"For log-scaled questions, lower_bound ({lo}) must be > zero_point ({zp})"
            )
    if cdf_size < 2:
        raise ValueError(f"cdf_size must be >= 2, got {cdf_size}")
    return lo, hi, zp, int(cdf_size)


def nominal_to_cdf_location(
    nominal_value: float,
    lower_bound: float,
    upper_bound: float,
    zero_point: float | None = None,
) -> float:
    """Map real-world nominal value to CDF x-axis location (0 at lower_bound, 1 at upper_bound)."""
    x = _ensure_finite(nominal_value, "nominal_value")
    lo, hi, zp, _ = validate_numeric_bounds(lower_bound, upper_bound, zero_point)
    span = hi - lo
    if zp is None:
        return (x - lo) / span
    deriv_ratio = (hi - zp) / (lo - zp)
    # Clamp slightly above zero_point if an open-lower percentile touches or dips below zero_point
    if x <= zp:
        x = zp + max(1e-12, 1e-9 * (lo - zp))
    arg = (x - lo) * (deriv_ratio - 1.0) + span
    if arg <= 0.0:
        arg = 1e-15
    return (math.log(arg) - math.log(span)) / math.log(deriv_ratio)


def cdf_location_to_nominal(
    cdf_location: float,
    lower_bound: float,
    upper_bound: float,
    zero_point: float | None = None,
) -> float:
    """Inverse of `nominal_to_cdf_location`."""
    u = _ensure_finite(cdf_location, "cdf_location")
    lo, hi, zp, _ = validate_numeric_bounds(lower_bound, upper_bound, zero_point)
    span = hi - lo
    if zp is None:
        return lo + span * u
    deriv_ratio = (hi - zp) / (lo - zp)
    return lo + span * (math.pow(deriv_ratio, u) - 1.0) / (deriv_ratio - 1.0)


def normalize_percentile_dict(
    percentiles: Mapping[float | int, float],
) -> list[tuple[float, float]]:
    """Normalize percentile keys (either 0..100 or 0..1) into sorted `(p in (0,1), value)` pairs."""
    if not percentiles:
        raise ValueError("percentiles mapping cannot be empty")
    parsed: list[tuple[float, float]] = []
    raw_keys = [_ensure_finite(float(k), "percentile_key") for k in percentiles.keys()]
    # Interpret as 0..100 if any key > 1.0
    is_percent_scale = any(k > 1.0 for k in raw_keys)
    for k, v in percentiles.items():
        kf = _ensure_finite(float(k), "percentile_key")
        vf = _ensure_finite(float(v), "percentile_value")
        p = kf / 100.0 if is_percent_scale else kf
        if p <= 0.0 or p >= 1.0:
            raise ValueError(f"Percentile probability must be in (0, 1), got {p} (from key {k!r})")
        parsed.append((p, vf))

    if len(parsed) < 2:
        raise ValueError("At least 2 percentile points are required to build a CDF")

    parsed.sort(key=lambda item: item[0])
    # Reject duplicate percentile keys
    for i in range(len(parsed) - 1):
        if parsed[i + 1][0] <= parsed[i][0]:
            raise ValueError("Percentile keys must be strictly distinct")

    # Enforce non-decreasing values by isotonic repair (sort values if minor LLM inversion)
    values = [v for _, v in parsed]
    if any(values[i + 1] < values[i] for i in range(len(values) - 1)):
        raise ValueError("Percentile values must be non-decreasing with increasing percentile")

    return parsed


def repair_percentile_inversions(
    percentiles: Mapping[float | int, float],
    max_inversion_frac: float = 0.05,
) -> dict[float, float]:
    """Sort away small value inversions; raise if they are large or the values are all equal.

    An inversion is "small" when it is at most `max_inversion_frac` of the overall value range.
    """
    keys = sorted(float(k) for k in percentiles)
    by_key = {float(k): _ensure_finite(v, "percentile_value") for k, v in percentiles.items()}
    values = [by_key[k] for k in keys]
    if len(values) < 2 or max(values) <= min(values):
        raise ValueError("Percentile values are degenerate")
    span = max(values) - min(values)
    worst = max(max(values[: i + 1]) - v for i, v in enumerate(values))
    if worst > max_inversion_frac * span:
        raise ValueError("Percentile values are too inconsistent to repair")
    return dict(zip(keys, sorted(values)))


def _dedup_knot_locations(knots: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """Ensure x-coordinates (`u`) are strictly increasing for interpolation."""
    if len(knots) < 2:
        raise ValueError("Need at least 2 knots")
    out: list[tuple[float, float]] = [(knots[0][0], knots[0][1])]
    eps = 1e-8
    for u, p in knots[1:]:
        prev_u, prev_p = out[-1]
        if p <= prev_p:
            continue
        if u <= prev_u + eps:
            u = prev_u + eps
        out.append((u, p))
    if len(out) < 2:
        u0, p0 = knots[0]
        u1, p1 = knots[-1]
        out = [(u0, p0), (max(u0 + eps, u1), max(p0 + eps, p1))]
    return out


def pchip_slopes(xs: Sequence[float], ys: Sequence[float]) -> list[float]:
    """Fritsch-Carlson monotone piecewise cubic Hermite slopes."""
    n = len(xs)
    if n < 2:
        return [0.0] * n
    h = [xs[i + 1] - xs[i] for i in range(n - 1)]
    delta = [(ys[i + 1] - ys[i]) / h[i] for i in range(n - 1)]
    if n == 2:
        return [delta[0], delta[0]]

    slopes = [0.0] * n
    # Interior points: weighted harmonic mean when adjacent secants share sign
    for i in range(1, n - 1):
        d_prev = delta[i - 1]
        d_next = delta[i]
        if d_prev == 0.0 or d_next == 0.0 or (d_prev > 0.0) != (d_next > 0.0):
            slopes[i] = 0.0
        else:
            w1 = 2.0 * h[i] + h[i - 1]
            w2 = h[i] + 2.0 * h[i - 1]
            slopes[i] = (w1 + w2) / (w1 / d_prev + w2 / d_next)

    # One-sided three-point shape-preserving endpoints
    def _endpoint(h0: float, h1: float, d0: float, d1: float) -> float:
        m = ((2.0 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
        if (m > 0.0) != (d0 > 0.0):
            return 0.0
        if (d0 > 0.0) != (d1 > 0.0) and abs(m) > abs(3.0 * d0):
            return 3.0 * d0
        return m

    slopes[0] = _endpoint(h[0], h[1], delta[0], delta[1])
    slopes[-1] = _endpoint(h[-1], h[-2], delta[-1], delta[-2])

    # Fritsch-Carlson overshoot guard: alpha^2 + beta^2 <= 9
    for i in range(n - 1):
        d = delta[i]
        if d == 0.0:
            slopes[i] = 0.0
            slopes[i + 1] = 0.0
        else:
            alpha = slopes[i] / d
            beta = slopes[i + 1] / d
            norm_sq = alpha * alpha + beta * beta
            if norm_sq > 9.0:
                tau = 3.0 / math.sqrt(norm_sq)
                slopes[i] = tau * alpha * d
                slopes[i + 1] = tau * beta * d

    return slopes


def eval_pchip(
    xs: Sequence[float],
    ys: Sequence[float],
    slopes: Sequence[float],
    x: float,
) -> float:
    """Evaluate monotone cubic Hermite spline at `x` (clamped linearly outside endpoints)."""
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    # Binary search segment
    lo_i = 0
    hi_i = len(xs) - 1
    while hi_i - lo_i > 1:
        mid = (lo_i + hi_i) // 2
        if xs[mid] <= x:
            lo_i = mid
        else:
            hi_i = mid
    h = xs[lo_i + 1] - xs[lo_i]
    t = (x - xs[lo_i]) / h
    t2 = t * t
    t3 = t2 * t
    h00 = 2.0 * t3 - 3.0 * t2 + 1.0
    h10 = t3 - 2.0 * t2 + t
    h01 = -2.0 * t3 + 3.0 * t2
    h11 = t3 - t2
    val = h00 * ys[lo_i] + h10 * h * slopes[lo_i] + h01 * ys[lo_i + 1] + h11 * h * slopes[lo_i + 1]
    # Safety clamp to segment endpoints (guarantees monotonicity even under float rounding)
    seg_lo = min(ys[lo_i], ys[lo_i + 1])
    seg_hi = max(ys[lo_i], ys[lo_i + 1])
    return min(seg_hi, max(seg_lo, val))


def _student_t_cdf_approx(z: float, df: float = 4.0) -> float:
    """Fast pure-stdlib Student-t CDF for small integer/even df (exact closed-form for df=2,4; smooth approx otherwise)."""
    if abs(df - 2.0) < 1e-6:
        return 0.5 + z / (2.0 * math.sqrt(2.0 + z * z))
    if abs(df - 4.0) < 1e-6:
        r = math.sqrt(4.0 + z * z)
        return 0.5 + (3.0 / 8.0) * (z / r) * (1.0 - (z * z) / (3.0 * (4.0 + z * z))) + (z / (8.0 * r))
    # Fallback: logistic approximation matched to df variance df/(df-2) for df > 2
    var_mult = df / (df - 2.0) if df > 2.0 else 3.0
    scale = math.sqrt(3.0 * var_mult) / math.pi
    val = z / max(scale, 1e-6)
    val = max(-40.0, min(40.0, val))
    return 1.0 / (1.0 + math.exp(-val))


def apply_tail_widening(
    cdf: Sequence[float],
    tail_mix_weight: float = 0.0,
    scale_multiplier: float = 1.6,
    student_df: float = 4.0,
) -> list[float]:
    """Mix a CDF with a heavier-tailed Student-t distribution centered on its own median & IQR.

    Operating directly on the CDF in `u`-space guarantees strict monotonicity and
    naturally handles linear, log-scaled, open, and closed questions without pushing
    nominal values below `zero_point`.
    """
    w = max(0.0, min(0.8, _ensure_finite(tail_mix_weight, "tail_mix_weight")))
    if w == 0.0 or len(cdf) < 3:
        return list(cdf)
    n = len(cdf)
    us = [i / (n - 1) for i in range(n)]

    def _quantile(q: float) -> float:
        if q <= cdf[0]:
            return 0.0
        if q >= cdf[-1]:
            return 1.0
        for i in range(n - 1):
            if cdf[i] <= q <= cdf[i + 1]:
                denom = cdf[i + 1] - cdf[i]
                if denom <= 1e-12:
                    return us[i]
                return us[i] + (us[i + 1] - us[i]) * (q - cdf[i]) / denom
        return 0.5

    q25 = _quantile(0.25)
    q50 = _quantile(0.50)
    q75 = _quantile(0.75)
    # Match spread using IQR -> scale (Student-t df=4 IQR ≈ 1.482)
    iqr = max(q75 - q25, 0.06)
    base_scale = iqr / 1.482
    scale = max(base_scale * max(1.0, scale_multiplier), 0.05)

    mixed: list[float] = []
    for u, f in zip(us, cdf):
        z = (u - q50) / scale
        t_val = _student_t_cdf_approx(z, df=student_df)
        mixed.append((1.0 - w) * f + w * t_val)
    return mixed


def project_interior_pmf(
    interior_pmf: Sequence[float],
    total_mass: float,
    min_step: float,
    max_step: float,
) -> list[float]:
    """Project interior PMF weights onto {p : min_step <= p_j <= max_step, sum(p) = total_mass}."""
    m = len(interior_pmf)
    if m == 0:
        return []
    if total_mass <= 0.0:
        raise ValueError(f"total_mass must be positive, got {total_mass}")

    # Guarantee feasibility even on degenerate tiny total_mass or tiny m
    eff_min = min(min_step, total_mass / m * 0.99)
    eff_max = max(max_step, total_mass / m * 1.01)

    cleaned = [max(0.0, float(x)) for x in interior_pmf]
    if sum(cleaned) <= 0.0:
        cleaned = [1.0] * m

    def _eval(scale: float) -> list[float]:
        return [min(eff_max, max(eff_min, scale * x)) for x in cleaned]

    # Use strictly positive floor for zero entries so multiplicative scaling can reach eff_max if needed
    floor_seed = max(1e-12, (sum(cleaned) / m) * 1e-6)
    cleaned = [max(floor_seed, x) for x in cleaned]

    lo = 0.0
    hi = 1.0
    while sum(_eval(hi)) < total_mass and hi < 1e12:
        hi *= 2.0

    best = _eval(hi)
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        cand = _eval(mid)
        s = sum(cand)
        best = cand
        if abs(s - total_mass) <= 1e-13:
            break
        if s < total_mass:
            lo = mid
        else:
            hi = mid

    # Exact tiny residual absorption without violating [eff_min, eff_max]
    diff = total_mass - sum(best)
    if abs(diff) > 0.0:
        if diff > 0.0:
            order = sorted(range(m), key=lambda idx: eff_max - best[idx], reverse=True)
            for idx in order:
                room = eff_max - best[idx]
                add = min(room, diff)
                best[idx] += add
                diff -= add
                if diff <= 1e-14:
                    break
        else:
            need = -diff
            order = sorted(range(m), key=lambda idx: best[idx] - eff_min, reverse=True)
            for idx in order:
                room = best[idx] - eff_min
                sub = min(room, need)
                best[idx] -= sub
                need -= sub
                if need <= 1e-14:
                    break

    return best


def standardize_cdf(
    raw_cdf: Sequence[float],
    open_lower_bound: bool,
    open_upper_bound: bool,
    min_step: float = MIN_CDF_STEP,
    open_bound_mass: float = OPEN_BOUND_MIN_MASS,
    include_cap_wiggle_room: bool = True,
) -> list[float]:
    """Standardize a raw CDF array to satisfy every Metaculus API validation rule."""
    n = len(raw_cdf)
    if n < 2:
        raise ValueError(f"CDF must have at least 2 points, got {n}")
    vals = [_ensure_finite(v, "cdf_point") for v in raw_cdf]
    # Force non-decreasing first
    for i in range(1, n):
        if vals[i] < vals[i - 1]:
            vals[i] = vals[i - 1]
    vals = [min(1.0, max(0.0, v)) for v in vals]

    # Exact Metaculus lower/upper mass rescaling
    scale_lo = 0.0 if open_lower_bound else vals[0]
    scale_hi = 1.0 if open_upper_bound else vals[-1]
    inbound_mass = scale_hi - scale_lo
    if inbound_mass <= 1e-9:
        # Degenerate forecast completely outside bounds: blend smoothly to uniform inside bounds
        vals = [i / (n - 1) for i in range(n)]
        scale_lo = 0.0
        scale_hi = 1.0
        inbound_mass = 1.0

    # Reserve boundary mass and minimum 0.01 uniform floor matching upstream Metaculus formula
    floor_mass = 0.01
    lower_reserve = open_bound_mass if open_lower_bound else 0.0
    upper_reserve = open_bound_mass if open_upper_bound else 0.0
    signal_weight = 1.0 - floor_mass - lower_reserve - upper_reserve

    shifted: list[float] = []
    for i, f in enumerate(vals):
        loc = i / (n - 1)
        rescaled = min(1.0, max(0.0, (f - scale_lo) / inbound_mass))
        shifted.append(signal_weight * rescaled + floor_mass * loc + lower_reserve)

    # Exact endpoint pins
    cdf_start = max(open_bound_mass, shifted[0]) if open_lower_bound else 0.0
    cdf_end = min(1.0 - open_bound_mass, shifted[-1]) if open_upper_bound else 1.0
    if cdf_end <= cdf_start:
        cdf_start = open_bound_mass if open_lower_bound else 0.0
        cdf_end = (1.0 - open_bound_mass) if open_upper_bound else 1.0

    interior_raw = [max(0.0, shifted[i + 1] - shifted[i]) for i in range(n - 1)]
    cap = get_max_pmf_value(n, include_wiggle_room=include_cap_wiggle_room)
    # Keep step at least MIN_CDF_STEP (and >= 0.01/(n-1) for discrete questions where n-1 < 200)
    eff_min_step = max(min_step, 0.01 / (n - 1)) if (n - 1) <= 200 else min_step
    total_interior = cdf_end - cdf_start

    interior = project_interior_pmf(
        interior_pmf=interior_raw,
        total_mass=total_interior,
        min_step=eff_min_step,
        max_step=cap,
    )

    out = [round(cdf_start, _ROUND_DECIMALS)]
    running = cdf_start
    for step in interior:
        running += step
        out.append(round(running, _ROUND_DECIMALS))

    # Exact endpoint restoration after rounding
    if not open_lower_bound:
        out[0] = 0.0
    if not open_upper_bound:
        out[-1] = 1.0
    else:
        out[-1] = min(1.0 - open_bound_mass, out[-1])

    # Final safety sweep ensuring rounding never violated min_step
    hard_cap = get_max_pmf_value(n, include_wiggle_room=False)
    for i in range(1, n):
        if out[i] - out[i - 1] < min_step:
            target = round(out[i - 1] + min_step, _ROUND_DECIMALS)
            if i < n - 1:
                out[i] = min(target, out[-1] - (n - 1 - i) * min_step)
            elif open_upper_bound:
                out[i] = min(1.0 - open_bound_mass, target)
    # Check hard cap safety (should already hold with 0.95 wiggle room)
    for i in range(n - 1):
        if out[i + 1] - out[i] > hard_cap:
            # Re-project slightly tighter if rounding pushed a bucket over hard cap
            tight_interior = project_interior_pmf(
                [out[j + 1] - out[j] for j in range(n - 1)],
                total_mass=out[-1] - out[0],
                min_step=min_step,
                max_step=hard_cap * 0.98,
            )
            rebuilt = [out[0]]
            acc = out[0]
            for s in tight_interior:
                acc += s
                rebuilt.append(round(acc, _ROUND_DECIMALS))
            if not open_upper_bound:
                rebuilt[-1] = 1.0
            out = rebuilt
            break

    return out


def build_numeric_cdf(
    percentiles: Mapping[float | int, float],
    lower_bound: float,
    upper_bound: float,
    open_lower_bound: bool = False,
    open_upper_bound: bool = False,
    zero_point: float | None = None,
    cdf_size: int = DEFAULT_CDF_SIZE,
    use_pchip: bool = True,
    tail_mix_weight: float = 0.0,
    tail_scale_multiplier: float = 1.6,
    student_df: float = 4.0,
) -> list[float]:
    """Build a strictly valid Metaculus continuous or discrete CDF from percentile estimates."""
    lo, hi, zp, n = validate_numeric_bounds(lower_bound, upper_bound, zero_point, cdf_size)
    parsed = normalize_percentile_dict(percentiles)

    # Convert declared percentiles into CDF-location (`u`) space
    knots: list[tuple[float, float]] = []
    for p, val in parsed:
        # Handle closed-bound edge buffering matching upstream Metaculus convention
        if not open_lower_bound and val < lo:
            val = lo
        if not open_upper_bound and val > hi:
            val = hi
        if zp is not None and val <= zp:
            if open_lower_bound:
                val = zp + max(1e-12, 1e-6 * (lo - zp))
            else:
                val = lo
        u = nominal_to_cdf_location(val, lo, hi, zp)
        knots.append((u, p))

    # Add explicit boundary anchors (0 and 1 in u-space)
    u_min_knot, p_min_knot = knots[0]
    u_max_knot, p_max_knot = knots[-1]

    if open_lower_bound:
        if u_min_knot > 0.0:
            # Place smooth tail anchor at half the lowest declared percentile
            knots.insert(0, (0.0, max(OPEN_BOUND_MIN_MASS, 0.5 * p_min_knot)))
        # Extrapolate left if lowest knot is strictly below 0
        if knots[0][0] > -1.0 and knots[0][1] > 0.0005:
            knots.insert(0, (min(-0.5, knots[0][0] - 0.5), 0.0))
    else:
        knots.insert(0, (0.0, 0.0))

    if open_upper_bound:
        if u_max_knot < 1.0:
            knots.append((1.0, min(1.0 - OPEN_BOUND_MIN_MASS, 1.0 - 0.5 * (1.0 - p_max_knot))))
        if knots[-1][0] < 2.0 and knots[-1][1] < 0.9995:
            knots.append((max(1.5, knots[-1][0] + 0.5), 1.0))
    else:
        knots.append((1.0, 1.0))

    knots.sort(key=lambda item: (item[0], item[1]))
    deduped = _dedup_knot_locations(knots)
    xs = [k[0] for k in deduped]
    ys = [k[1] for k in deduped]

    grid = [i / (n - 1) for i in range(n)]
    if use_pchip and len(xs) >= 3:
        slopes = pchip_slopes(xs, ys)
        raw_cdf = [eval_pchip(xs, ys, slopes, u) for u in grid]
    else:
        raw_cdf = []
        for u in grid:
            if u <= xs[0]:
                raw_cdf.append(ys[0])
            elif u >= xs[-1]:
                raw_cdf.append(ys[-1])
            else:
                for i in range(len(xs) - 1):
                    if xs[i] <= u <= xs[i + 1]:
                        t = (u - xs[i]) / (xs[i + 1] - xs[i])
                        raw_cdf.append(ys[i] + t * (ys[i + 1] - ys[i]))
                        break

    if tail_mix_weight > 0.0:
        raw_cdf = apply_tail_widening(
            raw_cdf,
            tail_mix_weight=tail_mix_weight,
            scale_multiplier=tail_scale_multiplier,
            student_df=student_df,
        )

    cdf = standardize_cdf(
        raw_cdf,
        open_lower_bound=open_lower_bound,
        open_upper_bound=open_upper_bound,
        min_step=MIN_CDF_STEP,
        open_bound_mass=OPEN_BOUND_MIN_MASS,
        include_cap_wiggle_room=True,
    )
    validate_cdf(cdf, open_lower_bound=open_lower_bound, open_upper_bound=open_upper_bound, cdf_size=n)
    return cdf


def build_discrete_cdf(
    percentiles: Mapping[float | int, float],
    lower_bound: float,
    upper_bound: float,
    inbound_outcome_count: int,
    open_lower_bound: bool = False,
    open_upper_bound: bool = False,
    zero_point: float | None = None,
    **kwargs: object,
) -> list[float]:
    """Convenience builder for Metaculus `discrete` questions (`cdf_size = inbound_outcome_count + 1`)."""
    if inbound_outcome_count < 1:
        raise ValueError(f"inbound_outcome_count must be >= 1, got {inbound_outcome_count}")
    return build_numeric_cdf(
        percentiles=percentiles,
        lower_bound=lower_bound,
        upper_bound=upper_bound,
        open_lower_bound=open_lower_bound,
        open_upper_bound=open_upper_bound,
        zero_point=zero_point,
        cdf_size=int(inbound_outcome_count) + 1,
        **kwargs,  # type: ignore[arg-type]
    )


def validate_cdf(
    cdf: Sequence[float],
    open_lower_bound: bool = False,
    open_upper_bound: bool = False,
    cdf_size: int | None = None,
    min_step: float = MIN_CDF_STEP,
    open_bound_mass: float = OPEN_BOUND_MIN_MASS,
    tol: float = 1e-8,
) -> None:
    """Strictly verify all Metaculus CDF constraints; raises `ValueError` on any violation."""
    n = len(cdf)
    if cdf_size is not None and n != cdf_size:
        raise ValueError(f"CDF length {n} != expected cdf_size {cdf_size}")
    if n < 2:
        raise ValueError(f"CDF length must be >= 2, got {n}")
    for i, val in enumerate(cdf):
        if math.isnan(val) or math.isinf(val):
            raise ValueError(f"CDF contains non-finite value at index {i}: {val!r}")
        if val < -tol or val > 1.0 + tol:
            raise ValueError(f"CDF value out of [0, 1] at index {i}: {val}")

    if open_lower_bound:
        if cdf[0] < open_bound_mass - tol:
            raise ValueError(f"Open lower bound requires cdf[0] >= {open_bound_mass}, got {cdf[0]}")
    else:
        if abs(cdf[0]) > tol:
            raise ValueError(f"Closed lower bound requires cdf[0] == 0.0, got {cdf[0]}")

    if open_upper_bound:
        if cdf[-1] > 1.0 - open_bound_mass + tol:
            raise ValueError(
                f"Open upper bound requires cdf[-1] <= {1.0 - open_bound_mass}, got {cdf[-1]}"
            )
    else:
        if abs(cdf[-1] - 1.0) > tol:
            raise ValueError(f"Closed upper bound requires cdf[-1] == 1.0, got {cdf[-1]}")

    max_pmf = get_max_pmf_value(n, include_wiggle_room=False)
    for i in range(n - 1):
        step = cdf[i + 1] - cdf[i]
        if step < min_step - tol:
            raise ValueError(
                f"CDF step too small at {i}->{i+1}: {step:.8f} < min_step {min_step}"
            )
        if step > max_pmf + tol:
            raise ValueError(
                f"PMF bucket too tall at {i}->{i+1}: {step:.8f} > max_pmf {max_pmf:.8f}"
            )


def normalize_multiple_choice(
    option_probabilities: Mapping[str, float],
    options: Sequence[str] | None = None,
    min_prob: float = MC_MIN_PROB,
    max_prob: float = MC_MAX_PROB,
) -> dict[str, float]:
    """Normalize arbitrary non-negative weights/percentages into a bounded probability simplex."""
    keys = list(options) if options is not None else list(option_probabilities.keys())
    if len(keys) < 2:
        raise ValueError(f"Multiple-choice question requires >= 2 options, got {len(keys)}")

    k = len(keys)
    eff_min = min(min_prob, 1.0 / k * 0.5)
    eff_max = max(max_prob, 1.0 / k)

    raw: list[float] = []
    for key in keys:
        if key not in option_probabilities:
            raise ValueError(f"Missing probability for option {key!r}")
        v = _ensure_finite(option_probabilities[key], f"option[{key!r}]")
        raw.append(max(0.0, v))

    total = sum(raw)
    if total <= 0.0:
        # Safe uniform fallback if all weights are zero
        probs = [1.0 / k] * k
    else:
        probs = [v / total for v in raw]

    # Iterative water-filling clamp onto [eff_min, eff_max] summing to 1.0
    fixed: dict[int, float] = {}
    for _ in range(k + 2):
        free = [i for i in range(k) if i not in fixed]
        if not free:
            break
        remaining = 1.0 - sum(fixed.values())
        free_sum = sum(probs[i] for i in free)
        if free_sum <= 0.0:
            share = remaining / len(free)
            cand = {i: share for i in free}
        else:
            cand = {i: probs[i] * remaining / free_sum for i in free}
        clamped_any = False
        for i, val in cand.items():
            if val < eff_min:
                fixed[i] = eff_min
                clamped_any = True
            elif val > eff_max:
                fixed[i] = eff_max
                clamped_any = True
        if not clamped_any:
            for i, val in cand.items():
                probs[i] = val
            break
    else:
        for i, val in fixed.items():
            probs[i] = val

    for i, val in fixed.items():
        probs[i] = val

    # Exact float-sum closure on the option with largest slack
    residual = 1.0 - sum(probs)
    if abs(residual) > 0.0:
        idx = (
            max(range(k), key=lambda i: eff_max - probs[i])
            if residual > 0.0
            else max(range(k), key=lambda i: probs[i] - eff_min)
        )
        probs[idx] += residual

    return {key: probs[i] for i, key in enumerate(keys)}


def validate_multiple_choice(
    option_probabilities: Mapping[str, float],
    options: Sequence[str],
    min_prob: float = MC_MIN_PROB,
    max_prob: float = MC_MAX_PROB,
    tol: float = 1e-8,
) -> None:
    """Validate simplex invariants for multiple-choice payloads."""
    if set(option_probabilities.keys()) != set(options):
        raise ValueError("option_probabilities keys must match question options exactly")
    total = 0.0
    for key in options:
        v = _ensure_finite(option_probabilities[key], f"option[{key!r}]")
        if v < min_prob - tol or v > max_prob + tol:
            raise ValueError(f"Option {key!r} probability {v} out of [{min_prob}, {max_prob}]")
        total += v
    if abs(total - 1.0) > tol:
        raise ValueError(f"Multiple-choice probabilities must sum to 1.0, got {total}")
