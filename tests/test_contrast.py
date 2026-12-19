import csv
import importlib.util
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from itertools import product
from pathlib import Path

from deltakd.contrast import build_contrasts


def synthetic(task, split, method, seed, wins):
    cells = [("choice", None, None)]
    if task == "schedule":
        cells = list(product(("meeting", "review", "room"), ("linked", "fixed"), ("keep", "move")))
    for i in range(4):
        for j, (field, rule, action) in enumerate(cells):
            yield dict(benchmark=task, split=split, method=method, seed=seed,
                       id=f"i{i}-{j}", group=f"g{i}", field=field, rule=rule, action=action,
                       changed=bool(i % 2), gold="A", pred="A" if i in wins or j else "B",
                       prompt=f"synthetic prompt {i} {j}")


class ContrastTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.out = self.root / "out"

    def write(self, name, rows):
        path = self.root / "input" / name
        path.mkdir(parents=True)
        (path / "predictions.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )

    def run_report(self):
        with redirect_stdout(io.StringIO()) as stdout:
            rows = build_contrasts(self.root / "input", self.out, draws=400)
        self.messages = stdout.getvalue()
        return rows

    def test_all_tasks_and_seed_breakdown(self):
        for seed in (17, 42, 73):
            for method, wins in (("delta", [1, 2, 3]), ("sft", [1]), ("distances", [0, 1]),
                                 ("shuffled", [0, 1, 2, 3])):
                batch = []
                for task, split in (("schedule", "test"), ("multiwoz", "test"),
                                    ("copa", "validation"), ("schedule", "validation")):
                    batch.extend(synthetic(task, split, method, seed, wins))
                self.write(f"{method}/{seed}", batch)
        results = self.run_report()
        self.assertEqual(len(results), 12)
        primary, = [r for r in results if r["scope"] == "primary"]
        self.assertEqual(primary["metric"], "group_accuracy")
        self.assertEqual(primary["denominator"], 4)
        self.assertEqual(primary["difference"], 0.5)
        self.assertEqual(primary["diff_17"], 0.5)
        self.assertEqual(primary["delta_42"], 0.75)
        self.assertEqual(primary["baseline_73"], 0.25)
        self.assertEqual(primary["groups"], 4)
        self.assertEqual(primary["seeds"], 3)
        with (self.out / "contrasts.csv").open(encoding="utf-8", newline="") as fp:
            table = list(csv.DictReader(fp))
        self.assertEqual(len(table), 12)
        self.assertEqual({float(r["baseline_score"]) for r in table
                          if r["baseline"] == "distances"}, {0.5})
        self.assertEqual({r["scope"] for r in table if r["benchmark"] == "copa"},
                         {"exploratory_retention"})
        self.assertEqual({float(r["difference"]) for r in table
                          if r["baseline"] == "shuffled"}, {-0.25})
        self.assertNotIn("synthetic prompt", str(table))
        if importlib.util.find_spec("matplotlib"):
            for name in ("contrasts", "contrasts-development"):
                for ext in ("svg", "png"):
                    self.assertGreater((self.out / f"{name}.{ext}").stat().st_size, 1000)

    def test_missing_pairs_do_not_mix_splits_or_use_two_seeds(self):
        for seed in (17, 42, 73):
            self.write(f"delta/{seed}", synthetic("multiwoz", "test", "delta", seed, [0]))
            split = "validation" if seed == 73 else "test"
            self.write(f"sft/{seed}", synthetic("multiwoz", split, "sft", seed, []))
        self.assertEqual(self.run_report(), [])
        self.assertIn("Missing pairs for seeds 73.", self.messages)
        self.assertEqual(len((self.out / "contrasts.csv").read_text().splitlines()), 1)
        self.write("missing", synthetic("multiwoz", "test", "sft", 73, []))
        result, = self.run_report()
        self.assertEqual(result["scope"], "exploratory_transfer")
        self.assertAlmostEqual(result["difference"], 0.25)

    def test_resampling_is_paired_across_seeds(self):
        for seed in (17, 42, 73):
            self.write(f"delta/{seed}", synthetic("copa", "validation", "delta", seed,
                                                   [0] if seed == 17 else []))
            self.write(f"sft/{seed}", synthetic("copa", "validation", "sft", seed,
                                                 [0] if seed == 42 else []))
        result, = self.run_report()
        self.assertEqual((result["ci95_low"], result["ci95_high"]), (0, 0))
        self.assertEqual(result["diff_42"], -0.25)

    def test_different_questions_fail(self):
        for seed in (17, 42, 73):
            for method in ("delta", "sft"):
                batch = list(synthetic("copa", "validation", method, seed, []))
                if seed == 17:
                    batch[0]["prompt"] = "mismatch"
                self.write(f"{method}/{seed}", batch)
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            self.run_report()
