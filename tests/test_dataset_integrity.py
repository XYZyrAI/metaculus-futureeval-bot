"""Integrity checks for the offline 48-question FutureEval benchmark fixture."""

from __future__ import annotations

import json
import unittest
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "backtest_questions.json"
PERCENTILE_KEYS = ("1", "5", "10", "20", "40", "50", "60", "80", "90", "95", "99")


def _parse_iso(ts: str) -> datetime:
    return datetime.fromisoformat(ts.replace("Z", "+00:00"))


class TestBacktestDatasetIntegrity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw = json.loads(DATA_PATH.read_text(encoding="utf-8"))
        cls.questions = cls.raw["questions"]

    def test_disclaimer_and_counts(self) -> None:
        self.assertIn("disclaimer", self.raw)
        self.assertIn("zero lookahead", self.raw["disclaimer"].lower())
        self.assertGreaterEqual(len(self.questions), 40)
        counts = self.raw["counts"]
        self.assertEqual(counts["total"], len(self.questions))
        self.assertGreaterEqual(counts["binary"], 20)
        self.assertGreaterEqual(counts["numeric"], 10)
        self.assertGreaterEqual(counts["discrete"], 5)
        self.assertGreaterEqual(counts["multiple_choice"], 5)
        self.assertEqual(counts["train"] + counts["test"], counts["total"])

    def test_unique_ids_and_zero_lookahead_cutoffs(self) -> None:
        ids = set()
        post_ids = set()
        q_ids = set()
        for q in self.questions:
            self.assertNotIn(q["id"], ids)
            self.assertNotIn(q["post_id"], post_ids)
            self.assertNotIn(q["question_id"], q_ids)
            ids.add(q["id"])
            post_ids.add(q["post_id"])
            q_ids.add(q["question_id"])

            pub = _parse_iso(q["publish_time"])
            cut = _parse_iso(q["cutoff_time"])
            res = _parse_iso(q["resolve_time"])
            self.assertLessEqual(pub, cut, f"Q{q['id']}: publish > cutoff")
            self.assertLess(cut, res, f"Q{q['id']}: cutoff >= resolve")
            self.assertGreaterEqual(len(q["news_articles"]), 3)
            for art in q["news_articles"]:
                art_dt = _parse_iso(art["published_at"])
                self.assertLessEqual(art_dt, cut, f"Lookahead leak in Q{q['id']}: {art['published_at']} > {q['cutoff_time']}")

    def test_type_specific_schemas(self) -> None:
        for q in self.questions:
            self.assertEqual(len(q["model_draws"]), 3)
            qtype = q["type"]
            if qtype == "binary":
                self.assertIn(q["true_resolution"], (0, 1))
                self.assertGreater(q["base_rate"], 0.0)
                self.assertLess(q["base_rate"], 1.0)
                for draw in q["model_draws"]:
                    self.assertGreater(draw["probability"], 0.0)
                    self.assertLess(draw["probability"], 1.0)
            elif qtype in ("numeric", "discrete"):
                sc = q["scaling"]
                self.assertLess(sc["range_min"], sc["range_max"])
                if sc["zero_point"] is not None:
                    self.assertGreater(sc["range_min"], sc["zero_point"])
                if qtype == "discrete":
                    self.assertGreaterEqual(q["inbound_outcome_count"], 2)
                for source_pcts in [q["base_rate"]["percentiles"]] + [d["percentiles"] for d in q["model_draws"]]:
                    self.assertEqual(tuple(source_pcts.keys()), PERCENTILE_KEYS)
                    vals = [source_pcts[k] for k in PERCENTILE_KEYS]
                    for a, b in zip(vals, vals[1:]):
                        if qtype == "discrete":
                            self.assertLessEqual(a, b, f"Decreasing discrete percentiles in Q{q['id']}: {vals}")
                        else:
                            self.assertLess(a, b, f"Non-strictly increasing percentiles in Q{q['id']}: {vals}")
                    if not q["open_lower_bound"]:
                        self.assertGreaterEqual(vals[0], sc["range_min"])
                    if not q["open_upper_bound"]:
                        self.assertLessEqual(vals[-1], sc["range_max"])
                if not q["open_lower_bound"]:
                    self.assertGreaterEqual(q["true_resolution"], sc["range_min"])
                if not q["open_upper_bound"]:
                    self.assertLessEqual(q["true_resolution"], sc["range_max"])
            elif qtype == "multiple_choice":
                opts = q["options"]
                self.assertGreaterEqual(len(opts), 3)
                self.assertIn(q["true_resolution"], opts)
                for probs in [q["base_rate"]["probabilities"]] + [d["probabilities"] for d in q["model_draws"]]:
                    self.assertEqual(set(probs.keys()), set(opts))
                    self.assertAlmostEqual(sum(probs.values()), 1.0, places=3)
                    for v in probs.values():
                        self.assertGreater(v, 0.0)
                        self.assertLess(v, 1.0)
            else:
                self.fail(f"Unknown question type: {qtype}")

    def test_covers_linear_log_open_and_closed_numeric(self) -> None:
        nums = [q for q in self.questions if q["type"] == "numeric"]
        has_linear_closed = any(q["scaling"]["zero_point"] is None and not q["open_lower_bound"] and not q["open_upper_bound"] for q in nums)
        has_linear_open = any(q["scaling"]["zero_point"] is None and (q["open_lower_bound"] or q["open_upper_bound"]) for q in nums)
        has_log = any(q["scaling"]["zero_point"] is not None for q in nums)
        has_shifted_log = any(q["scaling"]["zero_point"] not in (None, 0.0) for q in nums)
        has_outside_res = any(
            (q["open_upper_bound"] and q["true_resolution"] > q["scaling"]["range_max"])
            or (q["open_lower_bound"] and q["true_resolution"] < q["scaling"]["range_min"])
            for q in nums
        )
        self.assertTrue(has_linear_closed)
        self.assertTrue(has_linear_open)
        self.assertTrue(has_log)
        self.assertTrue(has_shifted_log)
        self.assertTrue(has_outside_res)


if __name__ == "__main__":
    unittest.main()
