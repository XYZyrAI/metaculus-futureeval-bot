"""Exact mathematical unit tests for `futureeval_bot.distributions`."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from futureeval_bot.distributions import (  # noqa: E402
    BINARY_MAX_PROB,
    BINARY_MIN_PROB,
    DEFAULT_CDF_SIZE,
    MC_MAX_PROB,
    MC_MIN_PROB,
    MIN_CDF_STEP,
    OPEN_BOUND_MIN_MASS,
    build_discrete_cdf,
    build_numeric_cdf,
    cdf_location_to_nominal,
    clamp_binary_probability,
    get_max_pmf_value,
    nominal_to_cdf_location,
    normalize_multiple_choice,
    validate_cdf,
    validate_multiple_choice,
    validate_numeric_bounds,
)


class TestBinaryAndSimplex(unittest.TestCase):
    def test_binary_clamping_bounds(self) -> None:
        self.assertEqual(clamp_binary_probability(0.0), BINARY_MIN_PROB)
        self.assertEqual(clamp_binary_probability(-0.5), BINARY_MIN_PROB)
        self.assertEqual(clamp_binary_probability(1.0), BINARY_MAX_PROB)
        self.assertEqual(clamp_binary_probability(1.8), BINARY_MAX_PROB)
        self.assertAlmostEqual(clamp_binary_probability(0.42), 0.42, places=10)

    def test_binary_rejects_nan_and_inf(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                clamp_binary_probability(bad)

    def test_multiple_choice_simplex_invariants(self) -> None:
        opts = ["A", "B", "C", "D"]
        normed = normalize_multiple_choice({"A": 40, "B": 30, "C": 20, "D": 10}, options=opts)
        validate_multiple_choice(normed, opts)
        self.assertAlmostEqual(sum(normed.values()), 1.0, places=10)
        self.assertAlmostEqual(normed["A"], 0.4, places=8)

    def test_multiple_choice_zero_weights_fallback_uniform(self) -> None:
        opts = ["X", "Y", "Z"]
        normed = normalize_multiple_choice({"X": 0.0, "Y": 0.0, "Z": 0.0}, options=opts)
        validate_multiple_choice(normed, opts)
        for v in normed.values():
            self.assertAlmostEqual(v, 1.0 / 3.0, places=9)

    def test_multiple_choice_extreme_clamp_still_sums_to_one(self) -> None:
        opts = ["A", "B", "C"]
        normed = normalize_multiple_choice({"A": 0.99999, "B": 0.0, "C": 0.0}, options=opts)
        validate_multiple_choice(normed, opts)
        self.assertGreaterEqual(normed["B"], MC_MIN_PROB - 1e-10)
        self.assertGreaterEqual(normed["C"], MC_MIN_PROB - 1e-10)
        self.assertLessEqual(normed["A"], MC_MAX_PROB + 1e-10)
        self.assertAlmostEqual(sum(normed.values()), 1.0, places=10)


class TestNumericAndDiscreteCDF(unittest.TestCase):
    def _sample_percentiles(self, lo: float, hi: float) -> dict[int, float]:
        fracs = [0.05, 0.12, 0.18, 0.28, 0.44, 0.50, 0.56, 0.72, 0.82, 0.88, 0.95]
        keys = [1, 5, 10, 20, 40, 50, 60, 80, 90, 95, 99]
        return {k: lo + f * (hi - lo) for k, f in zip(keys, fracs)}

    def test_linear_closed_and_open_bound_mass(self) -> None:
        pcts = self._sample_percentiles(10.0, 110.0)
        for ol, ou in ((False, False), (True, False), (False, True), (True, True)):
            cdf = build_numeric_cdf(
                pcts,
                lower_bound=10.0,
                upper_bound=110.0,
                open_lower_bound=ol,
                open_upper_bound=ou,
            )
            self.assertEqual(len(cdf), DEFAULT_CDF_SIZE)
            validate_cdf(cdf, open_lower_bound=ol, open_upper_bound=ou, cdf_size=DEFAULT_CDF_SIZE)
            if ol:
                self.assertGreaterEqual(cdf[0], OPEN_BOUND_MIN_MASS - 1e-9)
            else:
                self.assertEqual(cdf[0], 0.0)
            if ou:
                self.assertLessEqual(cdf[-1], 1.0 - OPEN_BOUND_MIN_MASS + 1e-9)
            else:
                self.assertEqual(cdf[-1], 1.0)
            for a, b in zip(cdf, cdf[1:]):
                self.assertGreaterEqual(b - a, MIN_CDF_STEP - 1e-9)
                self.assertLessEqual(b - a, get_max_pmf_value(DEFAULT_CDF_SIZE, include_wiggle_room=False) + 1e-9)

    def test_log_scale_zero_point_roundtrip_and_cdf(self) -> None:
        for lo, hi, zp in ((1.0, 1000.0, 0.0), (10.0, 800.0, -50.0), (120.0, 320.0, 60.0)):
            for u in (0.0, 0.2, 0.5, 0.85, 1.0):
                nom = cdf_location_to_nominal(u, lo, hi, zp)
                u_back = nominal_to_cdf_location(nom, lo, hi, zp)
                self.assertAlmostEqual(u_back, u, places=9)
            pcts = {
                1: cdf_location_to_nominal(0.05, lo, hi, zp),
                10: cdf_location_to_nominal(0.20, lo, hi, zp),
                50: cdf_location_to_nominal(0.50, lo, hi, zp),
                90: cdf_location_to_nominal(0.80, lo, hi, zp),
                99: cdf_location_to_nominal(0.95, lo, hi, zp),
            }
            cdf = build_numeric_cdf(
                pcts,
                lower_bound=lo,
                upper_bound=hi,
                open_lower_bound=True,
                open_upper_bound=True,
                zero_point=zp,
                tail_mix_weight=0.15,
            )
            validate_cdf(cdf, open_lower_bound=True, open_upper_bound=True, cdf_size=DEFAULT_CDF_SIZE)

    def test_discrete_inbound_outcome_count_and_tied_percentiles(self) -> None:
        # Matches Q9037-like small integer support with duplicate percentile values
        pcts = {1: 0.0, 5: 1.0, 10: 2.0, 20: 3.0, 40: 4.0, 50: 5.0, 60: 6.0, 80: 6.0, 90: 6.0, 95: 6.0, 99: 6.0}
        cdf = build_discrete_cdf(
            pcts,
            lower_bound=0.0,
            upper_bound=6.0,
            inbound_outcome_count=6,
            open_lower_bound=False,
            open_upper_bound=False,
        )
        self.assertEqual(len(cdf), 7)
        validate_cdf(cdf, open_lower_bound=False, open_upper_bound=False, cdf_size=7)

    def test_discrete_single_and_wide_buckets(self) -> None:
        for inbound in (2, 10, 50):
            pcts = {10: 1.0, 50: float(inbound) / 2.0, 90: float(inbound) - 1.0}
            cdf = build_discrete_cdf(
                pcts,
                lower_bound=0.0,
                upper_bound=float(inbound),
                inbound_outcome_count=inbound,
                open_lower_bound=True,
                open_upper_bound=True,
            )
            self.assertEqual(len(cdf), inbound + 1)
            validate_cdf(cdf, open_lower_bound=True, open_upper_bound=True, cdf_size=inbound + 1)

    def test_ultra_narrow_spike_respects_max_pmf_cap(self) -> None:
        # Extreme narrow cluster should be capped cleanly at Metaculus PMF ceiling
        pcts = {1: 49.90, 10: 49.95, 50: 50.00, 90: 50.05, 99: 50.10}
        cdf = build_numeric_cdf(pcts, lower_bound=0.0, upper_bound=100.0, open_lower_bound=False, open_upper_bound=False)
        validate_cdf(cdf, open_lower_bound=False, open_upper_bound=False, cdf_size=DEFAULT_CDF_SIZE)
        max_step = max(b - a for a, b in zip(cdf, cdf[1:]))
        self.assertLessEqual(max_step, get_max_pmf_value(DEFAULT_CDF_SIZE, include_wiggle_room=False) + 1e-9)

    def test_invalid_bounds_and_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            validate_numeric_bounds(10.0, 10.0)
        with self.assertRaises(ValueError):
            validate_numeric_bounds(20.0, 10.0)
        with self.assertRaises(ValueError):
            validate_numeric_bounds(0.0, 100.0, zero_point=0.0)
        with self.assertRaises(ValueError):
            validate_numeric_bounds(5.0, 100.0, zero_point=10.0)
        with self.assertRaises(ValueError):
            build_numeric_cdf({10: 50.0, 50: 40.0, 90: 60.0}, 0.0, 100.0)
        with self.assertRaises(ValueError):
            build_numeric_cdf({10: float("nan"), 90: 60.0}, 0.0, 100.0)
        with self.assertRaises(ValueError):
            build_numeric_cdf({}, 0.0, 100.0)


if __name__ == "__main__":
    unittest.main()
