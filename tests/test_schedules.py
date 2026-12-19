import unittest
from collections import Counter

from deltakd.schedules import generate


def minutes(value):
    hours, mins = map(int, value.split(":"))
    return 60 * hours + mins


class ScheduleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = generate()

    def test_generation(self):
        self.assertEqual(self.rows, generate(42))
        self.assertNotEqual(self.rows, generate(43))
        self.assertEqual(len({r["id"] for r in self.rows}), 3600)
        self.assertEqual([r["split"] for r in self.rows],
                         ["train"] * 2160 + ["validation"] * 480 + ["test"] * 960)
        self.assertEqual(generate(1, 0, 0, 0), [])
        self.assertEqual(len(generate(1, 0, 1, 2)), 36)
        for bad in (-1, 1.5, 1000):
            with self.assertRaises(ValueError):
                generate(n_train=bad)

    def test_group_integrity_and_answers(self):
        starts, families, directions = set(), {}, set()
        for i in range(0, len(self.rows), 12):
            group = self.rows[i:i + 12]
            self.assertEqual(len({r["group"] for r in group}), 1)
            self.assertEqual(len({r["prompt"].splitlines()[0] for r in group}), 1)
            mt, review = group[:4], group[4:8]
            before = (mt[0]["original"], review[0]["original"])
            self.assertNotIn(before, starts)
            starts.add(before)
            gap = mt[0]["offset_minutes"]
            for row in group:
                rule_text = row["prompt"].splitlines()[1]
                self.assertIn(f"{gap} minutes", rule_text)
                self.assertIn(before[1], rule_text)
                self.assertEqual(row["prompt"].splitlines()[4:6],
                                 [f"A) {row['options'][0]}", f"B) {row['options'][1]}"])
            move = next(v for v in mt[0]["options"] if v != before[0])
            directions.add(move < before[0])
            self.assertEqual(minutes(before[0]) - minutes(before[1]), gap)
            self.assertEqual(set(map(minutes, review[0]["options"])),
                             {minutes(before[1]), minutes(move) - gap})
            for j, field in enumerate(("meeting", "review", "room")):
                block = group[4 * j:4 * j + 4]
                self.assertEqual([(r["rule"], r["action"]) for r in block],
                                 [("linked", "keep"), ("linked", "move"),
                                  ("fixed", "keep"), ("fixed", "move")])
                self.assertEqual(len({r["prompt"].splitlines()[-1] for r in block}), 1)
                for k, row in enumerate(block):
                    self.assertEqual(row["field"], field)
                    self.assertEqual(row["options"], block[0]["options"])
                    self.assertEqual(len(set(row["options"])), 2)
                    self.assertEqual(families.setdefault(row["family"], row["split"]),
                                     row["split"])
                    self.assertEqual(row["prompt"].splitlines()[:3],
                                     mt[k]["prompt"].splitlines()[:3])
                    expected_change = k in ((1, 3), (1,), ())[j]
                    self.assertIs(row["changed"], expected_change)
                    answer = row["options"]["AB".index(row["gold"])]
                    self.assertEqual(answer != row["original"], expected_change)
                    if expected_change:
                        self.assertEqual(minutes(answer), minutes(move) - j * gap)
        self.assertEqual(directions, {False, True})
        self.assertEqual(len(families), 6)

    def test_balance_per_condition(self):
        for n in (0, 1, 5, 40):
            counts = Counter((r["split"], r["field"], r["rule"], r["action"], r["gold"])
                             for r in generate(3, n, n, n))
            for key in counts:
                self.assertLessEqual(abs(counts[key[:-1] + ("A",)] -
                                         counts[key[:-1] + ("B",)]), 1)


if __name__ == "__main__":
    unittest.main()
