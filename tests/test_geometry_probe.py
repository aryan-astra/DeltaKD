"""Training-only, two-dimensional teacher fixtures for the geometry diagnostic."""

import csv
import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path
from struct import pack, unpack
from unittest.mock import patch
from zipfile import ZipFile

from deltakd import geometry_probe as geometry
from deltakd import order_probe as probe


def _rows():
    for i, (new_meeting, new_review) in enumerate(
            [("09", "08"), ("11", "10"), ("12", "11"), ("13", "12")]):
        for field, old, new in (("meeting", "10", new_meeting), ("review", "09", new_review),
                                ("room", "Oak", "Ash")):
            for family in ("one", "two"):
                for rule, action in probe._CELLS:
                    changed = action == "move" and (
                        field == "meeting" or (field == "review" and rule == "linked"))
                    row = dict(
                        id=f"{i}-{family}-{field}-{rule}-{action}", split="train",
                        benchmark="schedule", pair_id=str(i), group=f"{i}-{family}", family=family,
                        field=field, rule=rule, action=action, changed=changed, original=old,
                        options=[old, new], gold="B" if changed else "A",
                        prompt=f"Meeting at 10. Room Oak. Review at 09.\n{family}\nA) {old}\n"
                               f"B) {new}\nWhich is correct? Answer A or B only.")
                    yield row if family == "one" else probe.swap(row)


def _write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf8")


def _teacher(folder, rows, reverse):
    folder.mkdir(parents=True)
    manifest = dict(model=probe.TEACHER[0], revision=probe.TEACHER[1], completed=True,
                    hash=hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
                    train_rows=len(rows), eval_rows=0,
                    config=dict(method="teacher", layer=21, seed=42, adapter=None, eval_batch=40))
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf8")
    _write(folder / "predictions.jsonl",
           (dict(r, method="teacher", seed=42, pred="A", logits=[0, 0], p_a=.5) for r in rows))
    # Gram triples (ll,ff,lf) = (2,2,0) and (2,4,2). Linked shifts cancel in state space.
    states = [-1, 0, 0, -1, -1, 0, 1, 0] if reverse else [1, 0, 0, 1, -1, 0, 0, 1]
    fixed = 2 if reverse else 1
    effect, = unpack("<f", pack("<f", math.sqrt(1 / 3) if reverse else 1))
    _write(folder / "signals.jsonl", (
        dict(group=r["group"], field=r["field"], linked=1, fixed=fixed,
             delta=1 - fixed, relative=effect) for r in rows[::4]))
    with ZipFile(folder / "teacher.pt", "w") as z:
        z.writestr("teacher/byteorder", b"little")
        for i, array in enumerate((states, [1, fixed], [0, 0] * 4, [effect])):
            z.writestr(f"teacher/data/{i}", pack(f"<{len(array)}f", *array) * (len(rows) // 4))


class GeometryProbeTest(unittest.TestCase):
    def test_exact_order_report_averages_grams_and_counts_schedules_once(self):
        with tempfile.TemporaryDirectory() as tmp, patch("builtins.print"):
            root = Path(tmp)
            source = root / "robust/data/mirrored.jsonl"
            source.parent.mkdir(parents=True)
            rows = list(_rows())
            _write(source, rows)
            with patch.multiple(probe, TRAIN=len(rows), VALIDATION=0,
                                INPUTS={"mirrored": probe._sha(source)}), patch.object(
                                    geometry, "_WIDTH", 2):
                reverse = probe._read(probe.prepare(root))
                _teacher(root / "robust/results/teacher", rows, False)
                _teacher(root / "probe/results/swapped", reverse, True)
                result = geometry.report(root)
                out = root / "probe/report"
                self.assertEqual(result, probe._load(out / "geometry.json"))
                self.assertEqual(result["schedules_by_collision"], dict(
                    new_meeting_equals_old_review=1, new_review_equals_old_meeting=1, none=2))
                with (out / "geometry_cases.csv").open(encoding="utf8") as f:
                    cases = list(csv.DictReader(f))
                self.assertEqual(len(cases), 4 * 3 * 2 * 3)
                mean = next(c for c in cases if c["estimator"] == "mean_gram")
                self.assertAlmostEqual(float(mean["cosine"]), 1 / math.sqrt(6))
                self.assertAlmostEqual(float(mean["log_linked"]), math.log(2))
                self.assertAlmostEqual(float(mean["log_fixed"]), math.log(3))
                self.assertAlmostEqual(float(mean["R"]), math.sqrt(3 / (5 + 1e-8)))
                with (out / "geometry.csv").open(encoding="utf8") as f:
                    stats = list(csv.DictReader(f))
                self.assertEqual({r["field"] for r in stats}, set(probe._FIELDS))
                self.assertEqual({(r["subset"], r["schedules"]) for r in stats},
                                 {("all", "4"), ("no_collision", "2")})
                self.assertTrue(all(r["raw_r"] == "" for r in stats))
                with patch.object(geometry, "_WIDTH", 3), self.assertRaisesRegex(
                        ValueError, "dimensions"):
                    geometry.report(root)

    def test_centering_and_pearson_use_paired_views(self):
        cases = [dict(family=f, fact_order=k) for k in (0, 0, 1, 1) for f in ("a", "b")]
        x = [2., 4., 4., 6., 5., 7., 7., 9.]
        residuals = geometry._center(x, cases, ("family", "fact_order"))
        self.assertEqual(residuals, [-1., -1., 1., 1.] * 2)
        self.assertAlmostEqual(geometry._pearson(residuals), 1.)
        self.assertAlmostEqual(geometry._pearson([1., 4., 2., 3., 3., 2.]), -1.)
        self.assertIsNone(geometry._pearson([1., 4., 1., 3.]))

    def test_overlapping_unbalanced_factors_need_repeated_centering(self):
        cases = [dict(family=f, fact_order=i < 2) for i, f in enumerate("abbcbc")]
        x = [13., 15., 5., 7., 5., 7.]
        residuals = geometry._center(x, cases, ("family", "fact_order"))
        self.assertLess(max(map(abs, residuals)), 1e-10)

    def test_reject_unexpected_split_or_bad_cache(self):
        rows = list(_rows())
        rows[0]["split"] = "validation"
        with self.assertRaisesRegex(ValueError, "training pairs"):
            list(geometry._cases(rows, [None] * 24, [None] * 24))
        with tempfile.TemporaryDirectory() as tmp, patch.object(geometry, "_WIDTH", 2), \
                patch.object(probe, "TRAIN", 4):
            path = Path(tmp) / "teacher.pt"
            for x, reason in ((math.nan, "nonfinite"), (1., "disagree")):
                with ZipFile(path, "w") as z:
                    z.writestr("teacher/byteorder", b"little")
                    z.writestr("teacher/data/0", pack("<8f", x, 0, 0, 1, -1, 0, 0, 1))
                with self.assertRaisesRegex(ValueError, reason):
                    geometry._grams(path, [{"linked": .25, "fixed": 1, "relative": 1}])
