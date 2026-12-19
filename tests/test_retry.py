import unittest
from itertools import product
from math import prod

from deltakd.retry import _decide, _score, _threshold


class RetryTests(unittest.TestCase):
    def test_validation_cutoff_no_labels_needed(self):
        rows = [dict(field="review", split="validation", logits=[i, 0]) for i in range(128)]
        self.assertEqual(_threshold(rows), 31.75)
        rows[0]["split"] = "test"
        with self.assertRaises(ValueError):
            _threshold(rows)

    def test_selective_retry_respects_starting_order_and_ties(self):
        self.assertEqual(_decide(0.25, 2, 0.25), (True, True, False))
        self.assertEqual(_decide(2, 0.25, 0.25), (True, False, True))
        self.assertEqual(_decide(-0.1, -0.1, 1), (False, True, False))

    def test_disjoint_outcomes_exhaust_all_failure_patterns(self):
        for flags in product((False, True), repeat=8):
            rows = [[(x, False, x) for x in side] for side in (flags[:4], flags[4:])]
            result = _score(rows, 0)
            self.assertEqual(result["complete"] + result["recoverable"] + result["stable_error"], 1)
            self.assertEqual(result["complete"], all(flags))
            self.assertEqual(result["oracle"], all(a or b for a, b in zip(flags[:4], flags[4:])))
            self.assertEqual(result["random_expected"], result["single"])
            self.assertEqual(result["vs_single"], result["rescued"] - result["harmed"])

    def test_random_baseline_matches_explicit_retry_patterns(self):
        rows = [[(False, True, True), (True, False, False), (True, False, True), (True, False, True)],
                [(True, True, False)] + [(True, False, True)] * 3]
        got = _score(rows, 0.25)
        expected = 0
        for start in rows:
            for flags in product((False, True), repeat=4):
                probability = prod(0.25 if f else 0.75 for f in flags)
                if all(r[2] if f else r[0] for f, r in zip(flags, start)):
                    expected += probability / 2
        self.assertEqual(got["random_expected"], expected)
        self.assertEqual(got["rescued"], 0.5)
        self.assertEqual(got["harmed"], 0.5)
