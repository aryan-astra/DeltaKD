import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from deltakd.report import build_report
from deltakd.schedules import generate


class ReportTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.source = Path(directory.name)
        self.output = self.source / "report"

    def write(self, path, rows):
        folder = self.source / path
        folder.mkdir(parents=True)
        (folder / "predictions.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )

    def read_csv(self, name):
        with (self.output / name).open(encoding="utf-8", newline="") as fp:
            return list(csv.DictReader(fp))

    def test_pair_only_within_split_and_seed(self):
        row = dict(benchmark="copa", split="test", id="a", field="effect", group="one",
                   method="delta", seed=1, pred="A", gold="A")
        self.write("a", [row, dict(row, split="validation"), dict(row, seed=2)])
        self.write("b/nested", [dict(row, method="sft", pred="B")])
        report = build_report(self.source, self.output)
        self.assertEqual(len(self.read_csv("summary.csv")), 4)
        pair, = self.read_csv("paired.csv")
        self.assertEqual((pair["split"], pair["seed"], pair["difference"]), ("test", "1", "1.0"))
        self.assertIn("+100.0", report.read_text(encoding="utf-8"))
        build_report(self.source, self.output, baseline="delta")
        self.assertEqual(self.read_csv("paired.csv")[0]["difference"], "-1.0")

    def test_incomplete_pairs_fail(self):
        row = dict(benchmark="copa", split="test", id="a", field="effect", group="one",
                   method="delta", seed=1, pred="A", gold="A")
        self.write("a", [row, dict(row, method="sft", id="b")])
        with self.assertRaisesRegex(ValueError, "ids"):
            build_report(self.source, self.output)

    def test_schedule_group_and_artifacts(self):
        rows = [dict(r, seed=3, method="features", pred=r["gold"])
                for r in generate(n_train=0, n_val=0, n_test=1)]
        rows[0]["pred"] = None
        self.write("nested", rows)
        build_report(self.source, self.output)
        summary, = self.read_csv("summary.csv")
        self.assertEqual(float(summary["primary"]), 0)
        self.assertAlmostEqual(float(summary["accuracy"]), 11 / 12)
        self.assertEqual(summary["invalid"], "1")
        self.assertEqual(self.read_csv("paired.csv"), [])
        if importlib.util.find_spec("matplotlib"):
            for ext in ("svg", "png"):
                self.assertGreater((self.output / f"schedule-test-3.{ext}").stat().st_size, 1000)

    def test_empty_source_fails(self):
        with self.assertRaisesRegex(ValueError, "No predictions"):
            build_report(self.source, self.output)
