import json
import unittest
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from deltakd import paired_prompts, schedules


class PairedPromptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = paired_prompts.generate()

    def test_disjoint_and_balanced(self):
        original = schedules.generate()
        self.assertEqual(self.rows, paired_prompts.generate(2027))
        self.assertEqual(len(self.rows), 1920)
        for key in ("id", "group", "prompt"):
            self.assertTrue({r[key] for r in original}.isdisjoint(r[key] for r in self.rows))
        self.assertEqual(len({r["id"] for r in self.rows}), 1920)
        self.assertEqual(len({r["prompt"] for r in self.rows}), 1920)
        self.assertEqual(len({r["group"] for r in self.rows}), 160)
        self.assertEqual(len({r["pair_id"] for r in self.rows}), 80)
        seen = {(original[i]["original"], original[i + 4]["original"])
                for i in range(0, len(original), 12)}
        order = Counter()
        for i in range(0, len(self.rows), 24):
            pair = self.rows[i:i + 24]
            starts = pair[0]["original"], pair[4]["original"]
            self.assertNotIn(starts, seen)
            seen.add(starts)
            order[tuple(r["gold"] for r in pair[:12:4])] += 1
        self.assertEqual(order, {k: 10 for k in product("AB", repeat=3)})

    def test_matched_rendering(self):
        keys = set(schedules.generate(1, 0, 0, 1)[0]) | {"pair_id"}
        stable = keys - {"id", "group", "family", "prompt"}
        for i in range(0, len(self.rows), 24):
            pair = self.rows[i:i + 24]
            name = f"paired-{i // 24:04d}"
            before = pair[0]["original"]
            after = pair[1]["options"]["AB".index(pair[1]["gold"])]
            args = dict(start=before, end=after, review=pair[4]["original"],
                        gap=pair[4]["offset_minutes"])
            self.assertNotEqual(before, after)
            self.assertEqual(len({r["prompt"].splitlines()[0] for r in pair}), 1)
            for left, right in zip(pair[:12], pair[12:], strict=True):
                self.assertEqual({k: left[k] for k in stable}, {k: right[k] for k in stable})
                self.assertEqual(left["prompt"].splitlines()[3:], right["prompt"].splitlines()[3:])
                for variant, row in enumerate((left, right)):
                    self.assertEqual(set(row), keys)
                    self.assertEqual(row["split"], "test")
                    self.assertEqual(row["benchmark"], "schedule")
                    self.assertEqual(row["pair_id"], name)
                    self.assertEqual(row["group"], f"{name}-{variant}")
                    self.assertEqual(row["family"], f"test-{variant}")
                    templates = schedules._FAMILIES["test"][variant]
                    policy = templates[("linked", "fixed").index(row["rule"])]
                    request = templates[("keep", "move").index(row["action"]) + 2]
                    self.assertEqual(row["prompt"].splitlines()[1:3],
                                     [policy.format(**args), request.format(**args)])

    def test_cli_creates_only_new_files(self):
        with TemporaryDirectory() as folder, redirect_stdout(StringIO()):
            path = Path(folder) / "paired" / "input.jsonl"
            args = ["--output", str(path)]
            paired_prompts.main(args)
            lines = path.read_text(encoding="utf8").splitlines()
            self.assertEqual([json.loads(line) for line in lines], self.rows)
            path.write_bytes(b"existing")
            with self.assertRaises(FileExistsError):
                paired_prompts.main(args)
            self.assertEqual(path.read_bytes(), b"existing")


if __name__ == "__main__":
    unittest.main()
