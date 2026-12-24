import unittest
from importlib.util import find_spec

AVAILABLE = find_spec("numpy") is not None
if AVAILABLE:
    import numpy as np

    from deltakd.contract_data import segments, label
    from deltakd.contract_grade import group_items, reply, paired, f1, apply


@unittest.skipUnless(AVAILABLE, "Full contract checks use the dependencies in CONTRACTS.md")
class ContractTest(unittest.TestCase):
    def test_offsets(self):
        text = "  First sample sentence. Second sample sentence!\n  " + "word " * 600
        positions = list(segments(text))
        self.assertEqual(text[slice(*positions[0])], "First sample sentence.")
        self.assertEqual(text[slice(*positions[1])], "Second sample sentence!")
        self.assertTrue(all(0 < b-a <= 780 for a, b in positions))
        self.assertTrue(all(a[1] <= b[0] for a, b in zip(positions, positions[1:])))

    def test_exclude_ambiguous(self):
        self.assertEqual([label(0, 10, [(s, 20)]) for s in (0, 7, 10)], [1, -1, 0])

    def test_items(self):
        rows = [dict(text="A legal sentence", type="X", id=0), dict(text="", type="X", id=1)]
        pool = [dict(text=rows[0]["text"], start=0, end=16, family="X", item=0)]
        self.assertEqual(group_items(pool, rows)[0], {0: [0], 1: []})
        self.assertEqual(reply(pool, []), "NONE")
        self.assertEqual(reply(pool, [0]), "<clause>A legal sentence</clause>")
        pool[0]["text"] = "missing"
        with self.assertRaises(ValueError):
            group_items(pool, rows)

    def test_same_item_resampling(self):
        perfect = dict(pred_words=10, correct_words=10, labels=1, found=1)
        wrong = dict(pred_words=0, correct_words=0, labels=1, found=0)
        raw = {m: [[perfect, wrong, perfect]] for m in
               ("student", "teacher", "labels", "self", "mismatch", "retrieval", "matched")}
        stats = paired(raw, ["same", "same", "other"], 60)
        self.assertTrue(all(r["contracts"] == 2 and r["low"] == r["high"] == 0 for r in stats))
        self.assertAlmostEqual(f1(np.array([[20, 10, 8, 6]])), 0.6)

    def test_no_test_normalization(self):
        params = dict(scales={"42": [1, 2]}, lexical=[5, 1], weight=0.5)
        values = {("student", 42): np.array([3, 500]), ("retrieval", 42): np.array([6, 10])}
        self.assertEqual(apply(values, params, "student")[0][0], 1)


if __name__ == "__main__":
    unittest.main()
