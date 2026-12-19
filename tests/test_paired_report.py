import csv
import importlib.util
import json
import math
import tempfile
import unittest
from pathlib import Path

from deltakd.paired_prompts import _render
from deltakd.paired_report import _score, build_report
from deltakd.schedules import generate


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf8")


def predictions(rows, method, seed):
    for row in rows:
        # SFT passes only wording 0. DeltaKD passes only wording 1.
        fail = (row["family"] == ("test-0" if method == "delta" else "test-1")
                and (row["field"], row["rule"], row["action"]) == ("room", "linked", "move"))
        pick_a = (row["gold"] == "A") != fail
        margin = (1 if fail else 3) * (1 if pick_a else -1)
        yield dict(row, method=method, seed=seed, pred="A" if pick_a else "B",
                   logits=[margin, 0], p_a=1 / (1 + math.exp(-margin)))


class PairedReportTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        groups = generate(n_train=0, n_val=0, n_test=2, seed=9)
        self.rows = [r for i in range(2) for family in (0, 1)
                     for r in _render(groups[12 * i:12 * i + 12], f"pair-{i}", family)]
        write(self.root / "input.jsonl", self.rows)
        for method in ("delta", "sft"):
            for seed in (17, 42, 73):
                write(self.root / "runs" / method / str(seed) / "predictions.jsonl",
                      predictions(reversed(self.rows), method, seed))
        self.file = self.root / "runs" / "sft" / "17" / "predictions.jsonl"

    def report(self):
        result = build_report(self.root / "runs", self.root / "input.jsonl", self.root / "report",
                              expected=2, draws=100)
        return {r["metric"]: r for r in result}

    def test_interaction_flip_rate_and_ensemble(self):
        rows = self.report()
        self.assertEqual(rows["family_gap"]["difference"], 2)
        self.assertEqual(rows["family_gap"]["ci95_low"], 2)
        self.assertEqual(rows["family_gap"]["ci95_high"], 2)
        self.assertEqual(rows["family_gap"]["schedules"], 2)
        self.assertEqual(rows["test_0"]["diff_42"], -1)
        self.assertEqual(rows["test_1"]["diff_17"], 1)
        self.assertEqual(rows["ensemble"]["sft"], 1)
        self.assertEqual(rows["ensemble_gain"]["delta"], 0.5)
        self.assertEqual(rows["ensemble_gain"]["difference"], 0)
        self.assertEqual(rows["both"]["sft"], 0)
        self.assertAlmostEqual(rows["flip_rate"]["delta"], 1 / 12)
        with (self.root / "report" / "pairs.csv").open(encoding="utf8", newline="") as fp:
            pairs = list(csv.DictReader(fp))
        self.assertEqual(len(pairs), 12)
        self.assertNotIn("prompt", pairs[0])
        if importlib.util.find_spec("matplotlib"):
            for ext in ("png", "svg"):
                self.assertGreater((self.root / "report" / f"paired.{ext}").stat().st_size, 500)

    def test_ties_choose_a(self):
        run = {"x": dict(gold="A", pred="B", logits=[-1, 1]),
               "y": dict(gold="A", pred="A", logits=[2, 0])}
        self.assertEqual(_score(run, [("x", "y")])["ensemble"], 1)

    def test_prediction_mismatches(self):
        rows = list(predictions(self.rows, "sft", 17))
        for patch in (dict(p_a=0.5), dict(logits=[0, 0]), dict(pair_id="other"),
                      dict(gold="B" if rows[0]["gold"] == "A" else "A")):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                write(self.file, [dict(rows[0], **patch), *rows[1:]])
                self.report()

    def test_incomplete_coverage_and_duplicate_predictions(self):
        rows = list(predictions(self.rows, "sft", 17))
        for batch in (rows[1:], rows + rows[:1]):
            write(self.file, batch)
            with self.assertRaises(ValueError):
                self.report()
        self.file.unlink()
        with self.assertRaises(ValueError):
            self.report()

    def test_identical_wordings_rejected(self):
        self.rows[12]["prompt"] = self.rows[0]["prompt"]
        write(self.root / "input.jsonl", self.rows)
        with self.assertRaisesRegex(ValueError, "two wordings"):
            self.report()
