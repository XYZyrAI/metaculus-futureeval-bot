"""Exact mathematical unit tests for `futureeval_bot.calibration`."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from futureeval_bot.calibration import (  # noqa: E402
    CalibrationParams,
    calibrate_binary,
    calibrate_multiple_choice,
    calibrate_numeric_cdf,
    effective_base_rate_alpha,
    effective_extremize_factor,
    logit,
    should_update_binary,
    should_update_cdf,
    should_update_mc,
    sigmoid,
)
from futureeval_bot.distributions import build_numeric_cdf, validate_cdf, validate_multiple_choice  # noqa: E402


class TestCalibrationMath(unittest.TestCase):
    def test_logit_sigmoid_inverse_and_symmetry(self) -> None:
        for p in (0.01, 0.15, 0.5, 0.73, 0.99):
            self.assertAlmostEqual(sigmoid(logit(p)), p, places=9)
            self.assertAlmostEqual(logit(1.0 - p), -logit(p), places=9)
        # Overflow safety
        self.assertGreaterEqual(sigmoid(1000.0), 1.0 - 1e-12)
        self.assertLessEqual(sigmoid(-1000.0), 1e-12)

    def test_binary_extremizing_invariance_at_half(self) -> None:
        for d in (0.6, 1.0, 1.4):
            res = calibrate_binary([0.5, 0.5, 0.5], base_rate=0.5, params=CalibrationParams(extremize_d=d, base_rate_alpha=0.25))
            self.assertAlmostEqual(res["probability"], 0.5, places=9)

    def test_disagreement_dampens_extremizing_factor(self) -> None:
        cfg = CalibrationParams(extremize_d=1.35)
        low_spread = effective_extremize_factor(1.35, 0.05, cfg)
        high_spread = effective_extremize_factor(1.35, 1.50, cfg)
        self.assertGreater(low_spread, high_spread)
        self.assertGreater(high_spread, 1.0)

    def test_horizon_damping_increases_base_rate_anchor(self) -> None:
        cfg = CalibrationParams(base_rate_alpha=0.25, horizon_base_rate_boost=0.15)
        short_a = effective_base_rate_alpha(0.25, 7.0, cfg)
        long_a = effective_base_rate_alpha(0.25, 180.0, cfg)
        self.assertGreater(long_a, short_a)
        self.assertAlmostEqual(short_a, 0.25, places=9)

    def test_calibrate_binary_base_rate_pull_and_extreme_models(self) -> None:
        res_no_br = calibrate_binary([0.85, 0.85, 0.85], base_rate=None, params=CalibrationParams(extremize_d=1.0))
        res_with_br = calibrate_binary([0.85, 0.85, 0.85], base_rate=0.30, params=CalibrationParams(extremize_d=1.0, base_rate_alpha=0.35))
        self.assertLess(res_with_br["probability"], res_no_br["probability"])
        self.assertGreater(res_with_br["probability"], 0.30)

        # Symmetry under flip p -> 1-p
        r1 = calibrate_binary([0.2, 0.3, 0.25], base_rate=0.4, params=CalibrationParams(extremize_d=1.0))
        r2 = calibrate_binary([0.8, 0.7, 0.75], base_rate=0.6, params=CalibrationParams(extremize_d=1.0))
        self.assertAlmostEqual(r1["probability"] + r2["probability"], 1.0, places=9)

    def test_numeric_cdf_calibration_widens_tails_and_preserves_validity(self) -> None:
        narrow_a = build_numeric_cdf({10: 44.0, 50: 50.0, 90: 56.0}, 0.0, 100.0, True, True, tail_mix_weight=0.0)
        narrow_b = build_numeric_cdf({10: 45.0, 50: 51.0, 90: 57.0}, 0.0, 100.0, True, True, tail_mix_weight=0.0)
        cal = calibrate_numeric_cdf(
            [narrow_a, narrow_b],
            open_lower_bound=True,
            open_upper_bound=True,
            horizon_days=90.0,
            params=CalibrationParams(cdf_base_tail_mix=0.15),
        )
        out = cal["continuous_cdf"]
        validate_cdf(out, open_lower_bound=True, open_upper_bound=True, cdf_size=201)
        # Tail mass at index 20 (u=0.10) should strictly increase after heavy-tail widening
        self.assertGreater(out[20], min(narrow_a[20], narrow_b[20]))
        self.assertLess(out[180], max(narrow_a[180], narrow_b[180]))

    def test_multiple_choice_calibration_preserves_simplex(self) -> None:
        opts = ["A", "B", "C", "D"]
        models = [
            {"A": 0.6, "B": 0.2, "C": 0.1, "D": 0.1},
            {"A": 0.5, "B": 0.3, "C": 0.1, "D": 0.1},
            {"A": 0.4, "B": 0.2, "C": 0.3, "D": 0.1},
        ]
        res = calibrate_multiple_choice(models, opts, base_rate={"A": 0.25, "B": 0.25, "C": 0.25, "D": 0.25}, horizon_days=60.0)
        probs = res["option_probabilities"]
        validate_multiple_choice(probs, opts)
        self.assertGreater(probs["A"], probs["D"])
        self.assertTrue(all(math.isfinite(v) for v in probs.values()))

    def test_hysteresis_thresholds_and_urgency(self) -> None:
        self.assertTrue(should_update_binary(None, 0.50))
        self.assertFalse(should_update_binary(0.50, 0.515, min_delta=0.025, hours_to_close=120.0))
        # Within 48h urgent window threshold halves (0.0125)
        self.assertTrue(should_update_binary(0.50, 0.515, min_delta=0.025, hours_to_close=24.0))

        self.assertFalse(should_update_mc({"A": 0.5, "B": 0.5}, {"A": 0.51, "B": 0.49}, min_l1_delta=0.04))
        self.assertTrue(should_update_mc({"A": 0.5, "B": 0.5}, {"A": 0.55, "B": 0.45}, min_l1_delta=0.04))

        c1 = [i / 10.0 for i in range(11)]
        c2 = [min(1.0, v + 0.01) for v in c1]
        c3 = [min(1.0, v + 0.08) for v in c1]
        self.assertFalse(should_update_cdf(c1, c2, min_ks_delta=0.03))
        self.assertTrue(should_update_cdf(c1, c3, min_ks_delta=0.03))


if __name__ == "__main__":
    unittest.main()
