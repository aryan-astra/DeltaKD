import json
import unittest
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from io import StringIO
from itertools import groupby, product
from pathlib import Path
from tempfile import TemporaryDirectory

from deltakd import paired_prompts, robust_data, schedules


class RobustDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = robust_data.generate()

    def test_splits_are_fresh_and_balanced(self):
        seen = set()
        for old in (schedules.generate(), paired_prompts.generate()):
            seen.update((old[i]["original"], old[i + 4]["original"])
                        for i in range(0, len(old), 12))
        self.assertEqual(len(seen), 380)
        self.assertEqual(len({r["id"] for r in self.rows}), 7296)
        self.assertEqual(len({r["prompt"] for r in self.rows}), 7296)
        self.assertEqual([r["split"] for r in self.rows],
                         ["train"] * 2304 + ["validation"] * 384 + ["test"] * 4608)
        for split, cases, styles, n in (("train", 96, 8, 2), ("validation", 16, 2, 2),
                                       ("test", 64, 6, 6)):
            rows = [r for r in self.rows if r["split"] == split]
            pairs = {key: list(values) for key, values in groupby(rows, lambda r: r["pair_id"])}
            self.assertEqual(len(pairs), cases)
            balance = Counter()
            for pair_id, pair in pairs.items():
                self.assertEqual(len(pair), 12 * n)
                self.assertEqual(len({r["group"] for r in pair}), n)
                self.assertEqual(len({r["prompt"].splitlines()[0] for r in pair}), 1)
                originals = {r["field"]: r["original"] for r in pair}
                key = originals["meeting"], originals["review"]
                self.assertNotIn(key, seen)
                seen.add(key)
                cells = defaultdict(list)
                families = {r["family"] for r in pair}
                for r in pair:
                    self.assertEqual(r["group"], f"{pair_id}-{r['family']}")
                    self.assertEqual(r["benchmark"], "schedule")
                    self.assertEqual(r["domain"], "calendar")
                    cells[r["field"], r["rule"], r["action"]].append(r)
                self.assertEqual(len(cells), 12)
                for matches in cells.values():
                    self.assertEqual({r["family"] for r in matches}, families)
                    for k in ("original", "changed", "options", "gold", "offset_minutes"):
                        self.assertTrue(all(r[k] == matches[0][k] for r in matches))
                    self.assertEqual(len({r["prompt"].split("\n", 3)[3] for r in matches}), 1)
                order = tuple(cells[f, "linked", "keep"][0]["gold"]
                              for f in ("meeting", "review", "room"))
                for family in families:
                    balance[family, order] += 1
            self.assertEqual(balance, {(f"{split}-{s}", order): cases * n // styles // 8
                                       for s in range(styles) for order in product("AB", repeat=3)})
        self.assertEqual(len(seen), 556)

    def test_training_pairs_and_quartet_order(self):
        strata = Counter()
        for i in range(0, 2304, 8):
            block = self.rows[i:i + 8]
            self.assertEqual(len({(r["field"], r["pair_id"]) for r in block}), 1)
            a, b = block[0]["family"], block[4]["family"]
            self.assertNotEqual(a, b)
            strata[a, b, block[0]["field"], block[0]["gold"]] += 1
        self.assertEqual(len(strata), 16 * 3 * 2)
        self.assertEqual(set(strata.values()), {3})
        for i in range(2304, len(self.rows), 12):
            self.assertEqual(len({r["group"] for r in self.rows[i:i + 12]}), 1)
        for i in range(0, len(self.rows), 4):
            q = self.rows[i:i + 4]
            self.assertEqual(len({(r["field"], r["group"]) for r in q}), 1)
            self.assertEqual([(r["rule"], r["action"]) for r in q],
                             list(product(("linked", "fixed"), ("keep", "move"))))

    def test_policies_and_length_control(self):
        review = {r["group"]: r["original"] for r in self.rows if r["field"] == "review"}
        for i in range(0, len(self.rows), 4):
            q = self.rows[i:i + 4]
            split, style = q[0]["family"].split("-")
            policy = 1 + (int(style) in robust_data._REQUEST_FIRST[split])
            policies = [r["prompt"].splitlines()[policy] for r in q]
            self.assertEqual(policies[::2], policies[1::2])
            self.assertNotEqual(policies[0], policies[2])
            for row, text in zip(q, policies):
                self.assertIn(review[row["group"]], text)
                self.assertIn(f"{row['offset_minutes']} minutes", text)
                self.assertNotRegex(text.lower(), r"\b(linked|fixed)\b")
            for a, b in zip(q[:2], q[2:]):
                self.assertEqual(a["prompt"].splitlines()[3 - policy],
                                 b["prompt"].splitlines()[3 - policy])
                if split != "train" or int(style) >= 6:
                    self.assertEqual(len(a["prompt"]), len(b["prompt"]))
                    self.assertEqual(len(a["prompt"].split()), len(b["prompt"].split()))

    def test_cli_writes_once(self):
        with TemporaryDirectory() as folder, redirect_stdout(StringIO()):
            args = ["--folder", folder]
            dev = Path(folder) / "development.jsonl"
            test = Path(folder) / "evaluation.jsonl"
            robust_data.main(args)
            for path, expected in ((dev, self.rows[:2688]), (test, self.rows[2688:])):
                lines = path.read_text(encoding="utf8").splitlines()
                self.assertEqual([json.loads(line) for line in lines], expected)
            dev.unlink()
            test.write_bytes(b"protected")
            with self.assertRaises(FileExistsError):
                robust_data.main(args)
            self.assertEqual(test.read_bytes(), b"protected")
            self.assertFalse(dev.exists())


if __name__ == "__main__":
    unittest.main()
