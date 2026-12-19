import csv
import importlib.util
import json
import tempfile
import unittest
from itertools import product
from pathlib import Path
from unittest.mock import patch

from deltakd.robust_data import _render
from deltakd.robust_inputs import swap
from deltakd.robust_report import _decision_checks, build_report
from deltakd.schedules import generate


def questions(n=2, copa=0):
    """Fresh synthetic schedules with the expected schema, never the study inputs."""
    source = generate(seed=599, n_train=0, n_val=0, n_test=n)
    rows = []
    for i, style in product(range(n), range(6)):
        group = source[12 * i:12 * i + 12]
        for r in _render(group, "test", f"pair-{i}", style):
            rows.append(dict(r, reversed=False))
            if r["field"] == "review":
                rows.append(dict(swap(r), reversed=True, id=r["id"] + "-reversed"))
    rows.extend(dict(id=f"item-{i}", group=f"item-{i}", benchmark="copa", split="validation",
                     prompt=f"Synthetic item {i}", field="choice", gold="AB"[i % 2])
                for i in range(copa))
    return rows


def predict(row, method, seed, fail=False):
    letter = "AB"[int((row["gold"] == "B") != fail)]
    return dict(row, pred=letter, method=method, seed=seed)


class DecisionTests(unittest.TestCase):
    def test_strict_superiority_and_inclusive_five_point_guard(self):
        rows = [dict(method="bridge", baseline=baseline, metric=metric, benchmark="schedule",
                     ci95_low=low, ci95_high=0.1, difference=0.02)
                for baseline, metric, low in (
                    ("consistency", "review_pass", 1e-17),
                    ("permuted", "review_pass", 0.00001),
                    ("consistency", "linked_move", -0.05),
                    ("consistency", "fixed_move", -0.05001))]
        self.assertEqual([r["passed"] for r in _decision_checks(rows[::-1])],
                         [False, True, True, False])
        with self.assertRaises(KeyError):
            _decision_checks(rows[:3])


class RobustReportTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "input"
        self.output = self.root / "output"
        self.rows = questions()

    def write(self, method, seed=42, rows=None, fail=lambda r: False):
        folder = self.source / str(seed) / method
        folder.mkdir(parents=True, exist_ok=True)
        batch = self.rows if rows is None else rows
        with (folder / "predictions.jsonl").open("w", encoding="utf8") as stream:
            for row in batch:
                stream.write(json.dumps(predict(row, method, seed, fail(row))) + "\n")

    def report(self, seeds=(42,)):
        return build_report(self.source, self.output, expected=2, draws=200, seeds=seeds)

    def test_all_methods_and_separate_copa(self):
        rows = questions(copa=100)
        seeds = (17, 42, 73)
        for method, seed in product(("plain", "mirror", "consistency", "bridge", "permuted"),
                                    seeds):
            self.write(method, seed, rows if seed == 42 else rows[::-1],
                       fail=lambda r: method == "consistency" and r.get("reversed", False))
        result = self.report(seeds)
        self.assertNotIn("decision", result)
        self.assertEqual(len(result["summary"]), 5)
        self.assertEqual(len(result["families"]), 30)
        self.assertEqual(len(result["seeds"]), 15)
        self.assertEqual(len(result["schedules"]), 30)
        self.assertEqual(len(result["copa"]), 5)
        self.assertEqual(result["copa"][0]["accuracy"], 1)
        primary, = [r for r in result["contrasts"] if r["scope"] == "primary"]
        self.assertEqual((primary["method"], primary["baseline"]), ("bridge", "consistency"))
        self.assertEqual(primary["units"], 2)
        self.assertEqual((primary["difference"], primary["ci95_low"], primary["ci95_high"]),
                         (1, 1, 1))
        self.assertEqual(len([r for r in result["contrasts"] if r["benchmark"] == "copa"]), 4)
        self.assertEqual(sum(r["metric"] == "review_pass" for r in result["contrasts"]), 4)
        with (self.output / "schedules.csv").open(encoding="utf8", newline="") as f:
            records = list(csv.DictReader(f))
        self.assertIn("test-5", records[0])
        self.assertNotIn("prompt", records[0])
        self.assertNotIn("Pilot subset", (self.output / "report.md").read_text(encoding="utf8"))
        if importlib.util.find_spec("matplotlib"):
            for ext in ("png", "svg"):
                self.assertGreater((self.output / f"robust.{ext}").stat().st_size, 1500)

    @patch("deltakd.robust_report._figure", return_value=False)
    def test_one_reversed_mistake_per_selected_style(self, _):
        self.write("mirror", fail=lambda r: r["family"] == "test-0" and r["reversed"]
                   and r["rule"] == "linked" and r["action"] == "move")
        results = self.report()
        arm, = results["summary"]
        self.assertAlmostEqual(arm["review_pass"], 5 / 6)
        self.assertEqual(arm["full_pass"], 1)
        self.assertEqual(arm["one_pass_mean"], 1)
        first = results["families"][0]
        self.assertEqual(first["review_accuracy"], 7 / 8)
        self.assertEqual(first["order_flip"], 1 / 4)
        self.assertEqual(first["linked_move"], 1 / 2)
        self.assertEqual(first["fixed_move"], 1)
        self.assertEqual(first["one_order_pass"], 1 / 2)
        self.assertEqual(first["review_pass"], 0)
        self.assertEqual(results["seeds"][0]["test-0"], 0)
        self.assertEqual(results["seeds"][0]["test-1"], 1)
        self.assertFalse(results["contrasts"])
        self.assertNotIn("copa", results)
        self.assertIn("Pilot subset", (self.output / "report.md").read_text(encoding="utf8"))

    @patch("deltakd.robust_report._figure", return_value=False)
    def test_cluster_resampling_keeps_seeds_and_methods_together(self, _):
        for seed in (17, 42, 73):
            self.write("mirror", seed)
            for method in ("bridge", "consistency"):
                missed = seed == (42 if method == "bridge" else 17)
                self.write(method, seed, fail=lambda r: missed and r["pair_id"] == "pair-0"
                           and r["field"] == "review")
        result = self.report((17, 42, 73))
        primary, = [r for r in result["contrasts"] if r["scope"] == "primary"]
        self.assertEqual((primary["diff_17"], primary["diff_42"]), (0.5, -0.5))
        self.assertEqual((primary["difference"], primary["ci95_low"], primary["ci95_high"]),
                         (0, 0, 0))
        bridge, = [r for r in result["summary"] if r["method"] == "bridge"]
        self.assertAlmostEqual(bridge["ci95_low"], 2 / 3)
        self.assertEqual(bridge["ci95_high"], 1)
        self.assertEqual(bridge["order_flip"], 0)

    def test_reversal_integrity(self):
        reverse = next(i for i, r in enumerate(self.rows) if r["reversed"])
        row = self.rows[reverse]
        for change in (dict(gold="B" if row["gold"] == "A" else "A"),
                       dict(prompt=row["prompt"].replace("Which", "WHICH")),
                       dict(options=row["options"][::-1]), dict(group="unmatched"),
                       dict(reversed=False), dict(pair_id="pair-1")):
            rows = list(self.rows)
            rows[reverse] = dict(row, **change)
            self.write("mirror", rows=rows)
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.report()

    def test_duplicate_missing_and_partial_copa_rejected(self):
        for rows in (self.rows[:-1], self.rows + self.rows[:1], questions(copa=99)):
            self.write("mirror", rows=rows)
            with self.assertRaises(ValueError):
                self.report()

    def test_missing_mirror_inconsistent_seeds_and_different_prompts(self):
        self.write("plain")
        with self.assertRaisesRegex(ValueError, "Mirror"):
            self.report()
        self.write("mirror")
        self.write("plain", 17)
        with self.assertRaisesRegex(ValueError, "matched seeds"):
            self.report((17, 42))
        self.write("mirror", 17, rows=[dict(self.rows[0], prompt="changed")] + self.rows[1:])
        with self.assertRaisesRegex(ValueError, "unmatched questions"):
            self.report((17, 42))
