"""Synthetic order reversals for the training-only teacher margin report."""

import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from deltakd import interaction, order_probe as probe
from tests.test_order_probe import _examples, _export, _write


class InteractionTest(unittest.TestCase):
    def test_control_ranking_and_zero_threshold_are_distinct(self):
        changed = (False, True, False, False)
        # A larger rule effect for keep than move, but a perfect local ranking.
        r = interaction._score((3, 5, -4, 1), changed)
        self.assertEqual((r["move"], r["keep"], r["interaction"]), (4, 7, -3))
        self.assertTrue(r["linked_move_top"])
        self.assertFalse(r["perfect_zero"])
        # Positive interaction alone need not put the linked move above the other scores.
        r = interaction._score((-4, 2, 2, -1), changed)
        self.assertTrue(r["positive_interaction"])
        self.assertFalse(r["linked_move_top"])
        self.assertFalse(interaction._score((-1, 0, -1, -1), changed)["perfect_zero"])

    def test_mean_before_scoring_and_position_not_export(self):
        # Fix an underlying semantic score and add a large constant preference for A.
        left, right = [], []
        for row in _examples()[8:16]:
            sign = 1 if row["gold"] == "A" else -1
            left.append(dict(row, logits=[4 + sign, 0]))
            right.append(dict(probe.swap(row), logits=[4 - sign, 0]))
        rows = {(r["family"], r["order"]): r for r in interaction._cases(left, right)}
        for family in ("one", "two"):
            self.assertEqual(rows[family, "original_A"]["linked_move"], -3)
            self.assertEqual(rows[family, "original_B"]["linked_move"], 5)
            self.assertFalse(rows[family, "original_A"]["perfect_zero"])
            self.assertFalse(rows[family, "original_B"]["perfect_zero"])
            self.assertTrue(rows[family, "mean"]["perfect_zero"])
            self.assertEqual(rows[family, "mean"]["interaction"], 2)
        self.assertEqual(rows["one", "mirrored"]["linked_move"], -3)
        self.assertEqual(rows["two", "mirrored"]["linked_move"], 5)
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            list(interaction._cases(left, right[::-1]))

    def test_cli_joint_schedule_bootstrap_and_validation_exclusion(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        source = root / "robust/data/mirrored.jsonl"
        source.parent.mkdir(parents=True)
        rows = _examples()
        _write(source, rows)
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(patch.multiple(probe, TRAIN=48, VALIDATION=1,
                                         INPUTS={"mirrored": probe._sha(source)}))
        reversed_path = probe.prepare(root)
        _export(root / "robust/results/teacher", rows)
        _export(root / "probe/results/swapped", probe._read(reversed_path))
        interaction.main(["--root", str(root), "--draws", "100"])
        out = root / "probe/report"
        result = json.loads((out / "interaction.json").read_text(encoding="utf8"))
        self.assertEqual(result, interaction.report(root, draws=100))
        stats = {(r["field"], r["metric"]): r for r in result["metrics"] if r["order"] == "mean"}
        review = stats["review", "interaction"]
        self.assertEqual((review["mean"], review["ci95_low"], review["ci95_high"]), (1, 0, 2))
        self.assertEqual(stats["meeting", "interaction"]["mean"], 0)
        self.assertEqual(stats["room", "interaction"]["mean"], 0)
        for field in probe._FIELDS:
            self.assertEqual(stats[field, "perfect_zero"]["count"], 2)
            self.assertEqual(stats[field, "perfect_zero"]["total"], 4)
            self.assertEqual(stats[field, "both_perfect_zero"]["count"], 1)
            self.assertEqual(stats[field, "both_perfect_zero"]["total"], 2)
        with (out / "interaction_cases.csv").open(encoding="utf8") as fp:
            self.assertEqual(len(list(csv.DictReader(fp))), 2 * 3 * 2 * 5)
        with (out / "interaction.csv").open(encoding="utf8") as fp:
            self.assertEqual(len(list(csv.DictReader(fp))), len(result["metrics"]))
        reversed_path.write_bytes(source.read_bytes())
        with self.assertRaisesRegex(ValueError, "reversal"):
            interaction.report(root, 100)
