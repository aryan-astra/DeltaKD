"""Tiny synthetic teacher exports for the training-only position probe."""

import csv
import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from struct import pack
from unittest.mock import patch
from zipfile import ZipFile

from deltakd import order_probe as probe
from deltakd.robust_inputs import swap


def _write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf8")


def _examples():
    rows = []
    for pair in ("first", "second"):
        for field in ("meeting", "review", "room"):
            for style in ("one", "two"):
                group = pair + "-" + style
                for rule, action in probe._CELLS:
                    change = action == "move" and (
                        field == "meeting" or (field == "review" and rule == "linked"))
                    row = dict(
                        id=str(len(rows)), benchmark="schedule", split="train", group=group,
                        pair_id=pair, family=style, field=field, rule=rule, action=action,
                        original="old", options=["old", "new"], changed=change,
                        gold="B" if change else "A",
                        prompt=f"{pair} {style} {rule} {action} {field}\nA) old\nB) new\n"
                               "Which is correct? Answer A or B only.",
                    )
                    rows.append(row if style == "one" else swap(row))
    return rows + [dict(rows[0], id="ignored", split="validation")]


def _export(folder, rows):
    folder.mkdir(parents=True)
    digest = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    manifest = dict(
        model=probe.TEACHER[0], revision=probe.TEACHER[1], completed=True, hash=digest,
        train_rows=len(rows) - 1, eval_rows=1,
        config=dict(method="teacher", layer=21, seed=42, adapter=None, eval_batch=40),
    )
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf8")
    signals, predictions = [], []
    for i, row in enumerate(rows[:-1]):
        # A correct model for case one. For case two the model always answers A.
        pred = row["gold"] if row["pair_id"] == "first" else "A"
        logit = 1 if pred == "A" else -1
        predictions.append(dict(row, method="teacher", seed=42, pred=pred, logits=[logit, 0],
                                p_a=.73105858 if pred == "A" else .26894142))
        if i % 4 == 0:
            effect = {"one": [.25, .75], "two": [.5, .25]}[row["family"]]
            signals.append(dict(group=row["group"], field=row["field"], linked=.25,
                                fixed=.25, delta=0, relative=effect[row["options"].index("old")]))
    # Poisoned prediction has no score or label. It must never contribute.
    _write(folder / "predictions.jsonl", predictions + [{"split": "validation"}])
    _write(folder / "signals.jsonl", signals)
    with ZipFile(folder / "teacher.pt", "w") as z:
        z.writestr("teacher/byteorder", b"little")
        for i, xs in enumerate(([.25, .25] * len(signals),
                                [x for row in predictions for x in row["logits"]],
                                [row["relative"] for row in signals]), start=1):
            z.writestr(f"teacher/data/{i}", pack(f"<{len(xs)}f", *xs))


class OrderProbeTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "robust/data/mirrored.jsonl"
        self.source.parent.mkdir(parents=True)
        self.rows = _examples()
        _write(self.source, self.rows)
        self.enterContext(patch.multiple(probe, TRAIN=48, VALIDATION=1,
                                         INPUTS={"mirrored": probe._sha(self.source)}))
        self.log = self.enterContext(redirect_stdout(io.StringIO()))
        self.swapped = probe.prepare(self.root)
        self.folder = self.root / "probe/results/swapped"
        _export(self.root / "robust/results/teacher", self.rows)
        _export(self.folder, probe._read(self.swapped))

    def test_reverse_every_row_print_hash_and_never_overwrite(self):
        self.assertEqual(probe._read(self.swapped), [swap(r) for r in self.rows])
        self.assertIn(probe._sha(self.swapped), self.log.getvalue())
        with self.assertRaises(FileExistsError):
            probe.prepare(self.root)
        self.swapped.write_bytes(self.source.read_bytes())
        with self.assertRaisesRegex(ValueError, "reversal"):
            probe.report(self.root, 16)
        self.source.write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "input"):
            probe.prepare(self.root)

    def test_paired_outputs_and_hidden_effects(self):
        summary = probe.report(self.root, 100)
        self.assertEqual(summary, probe.report(self.root, 100))
        field = summary["fields"]["review"]
        self.assertEqual(field["schedules"], 2)
        self.assertEqual(field["questions_per_run"], 16)
        self.assertEqual(field["counts"]["order_flip"], dict(count=8, total=16))
        self.assertEqual(field["counts"]["linked_move_original_A"], dict(count=2, total=4))
        self.assertEqual(field["counts"]["quartet_pass"], dict(count=4, total=8))
        self.assertEqual(field["counts"]["both_orders_pass"], dict(count=2, total=4))
        self.assertEqual(field["output"], dict(
            accuracy=.75, order_flip=.5, linked_move_original_A=.5, linked_move_original_B=1,
            linked_move_A_minus_B=-.5, quartet_pass=.5, both_orders_pass=.5))
        self.assertEqual(field["feature"], dict(
            order_abs_change_R=.375, wording_abs_change_R=.125, wording_minus_order_R=-.25,
            wording_abs_change_same_order_R=.375, order_A_minus_B_R=-.125))
        self.assertEqual(field["ci95"]["order_flip"], [0., 1.])
        self.assertEqual(field["ci95"]["wording_minus_order_R"], [-.25, -.25])
        out = self.root / "probe/report"
        self.assertEqual(probe._load(out / "summary.json"), summary)
        with (out / "cases.csv").open(encoding="utf8") as stream:
            cases = list(csv.DictReader(stream))
        self.assertEqual(len(cases), 6)
        self.assertEqual([float(c["order_flip"]) for c in cases if c["field"] == "review"],
                         [0., 1.])

    def test_wrong_manifest_predictions_and_signals_fail_before_reporting(self):
        path = self.folder / "manifest.json"
        manifest = probe._load(path)
        for bad in (dict(hash="wrong"), dict(completed=False), dict(revision="wrong"),
                    dict(config=dict(manifest["config"], layer=17))):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "manifest"):
                path.write_text(json.dumps(dict(manifest, **bad)), encoding="utf8")
                probe.report(self.root, 8)
        path.write_text(json.dumps(manifest), encoding="utf8")
        for name, changes in (
            ("predictions", [dict(id="other"), dict(prompt="tampered"), dict(p_a=.5),
                             dict(seed=73), dict(split="validation")]),
            ("signals", [dict(group="other"), dict(delta=.4), dict(relative=float("nan")),
                         dict(relative=.125)]),  # Valid range, inconsistent with the cache.
        ):
            path = self.folder / f"{name}.jsonl"
            rows = probe._read(path)
            for change in changes:
                with self.subTest(change=change), self.assertRaises(ValueError):
                    _write(path, [dict(rows[0], **change), *rows[1:]])
                    probe.report(self.root, 8)
            with self.assertRaises(ValueError):
                _write(path, rows[1:])
                probe.report(self.root, 8)
            _write(path, rows)
        self.assertFalse((self.root / "probe/report").exists())

    def test_choice_effect_is_distinct_from_quartet_pass(self):
        # Only one of the four cells flips. The second order no longer passes.
        original = self.rows[8:12]
        views = {}
        for number, family in enumerate(("one", "two")):
            for pos in "AB":
                block = original if pos == "A" else [swap(row) for row in original]
                predicted = [dict(row, pred=row["gold"]) for row in block]
                if pos == "B":
                    predicted[1]["pred"] = "B"
                views["first", "review", family, pos] = predicted, number * .125
        row = probe._case("first", "review", ["one", "two"], views)
        self.assertEqual(row["order_flip"], .25)
        self.assertEqual(row["quartet_pass"], .5)
        self.assertEqual(row["both_orders_pass"], 0.)
        self.assertEqual(row["order_abs_change_R"], 0.)
        self.assertEqual(row["wording_abs_change_R"], .125)
