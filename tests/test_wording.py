import unittest

from deltakd.wording import _pool, _summarize


class WordingTests(unittest.TestCase):
    def test_complementary_errors_and_both_orders(self):
        target = [False, True, False, False, True, False, True, True]
        view = [1.0 if x else -1.0 for x in target]
        a, b = view.copy(), view.copy()
        a[1] = -0.25
        b[5] = 0.5
        baseline = _summarize([a, b], target, 1)
        self.assertEqual(baseline["pass8"], 0)
        self.assertEqual(baseline["flip"], 0.25)
        self.assertEqual(baseline["pass4"], 0.5)
        pooled = _summarize([a, b], target, 2)
        self.assertEqual(pooled["pass8"], 1)
        self.assertEqual(pooled["flip"], 0)
        self.assertEqual(pooled["ties"], 0)

    def test_ties_choose_a_and_order_of_views_is_irrelevant(self):
        a, b, labels = [1] * 8, [-1] * 8, [True] * 4 + [False] * 4
        out = _pool([a, b], labels)
        self.assertEqual(out["ties"], 1)
        self.assertEqual(out["accuracy"], 0.5)
        self.assertEqual(out["pass4"], 0.5)
        self.assertEqual(out["flip"], 1)
        self.assertEqual(_summarize([a, b, a], labels, 2), _summarize([a, a, b], labels, 2))

    def test_invalid_data(self):
        with self.assertRaises(ValueError):
            _pool([[float("nan")] * 8], [True] * 8)
        with self.assertRaises(ValueError):
            _summarize([[0] * 8], [True] * 8, 2)
