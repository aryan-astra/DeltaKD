import unittest
from deltakd.primary import compare


def data(seed, wins):
    return [dict(id=str(i), group=str(i // 2), benchmark="multiwoz", split="test",
                 seed=seed, prompt="Prompt " + str(i), field="test", changed=True, gold="A",
                 pred="A" if i in wins else "B") for i in range(3)]


class PrimaryTest(unittest.TestCase):
    def test_count_each_dialogue_once_and_weight_by_size(self):
        pairs = {17: (data(17, [0, 1]), data(17, [2])),
                 42: (data(42, [0, 1]), data(42, [2]))}
        result = compare(pairs, draws=400)
        self.assertEqual((result["groups"], result["denominator"]), (2, 3))
        self.assertAlmostEqual(result["difference"], 1 / 3)
        self.assertEqual((result["ci95_low"], result["ci95_high"]), (-1, 1))

    def test_same_draws_across_seeds(self):
        result = compare({17: (data(17, [1]), data(17, [])),
                          42: (data(42, []), data(42, [1]))}, draws=200)
        self.assertEqual((result["ci95_low"], result["ci95_high"]), (0, 0))

    def test_different_inputs_fail(self):
        pairs = {s: (data(s, [1]), data(s, [])) for s in (17, 42)}
        pairs[17][0][0]["prompt"] = "changed"
        with self.assertRaises(ValueError):
            compare(pairs)
