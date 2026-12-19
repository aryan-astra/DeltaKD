import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from deltakd.signals import build_report, summarize_signals


def group(name, review, room, meeting):
    return [
        dict(group=name, field=field, linked=1 + gap, fixed=1, delta=gap)
        for field, gap in (("review", review), ("room", room), ("meeting", meeting))
    ]


class SignalTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.source = Path(folder.name) / "signals.jsonl"
        self.rows = group("a", .25, .25, .5)

    def write(self, rows):
        self.source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    def test_pair_before_taking_medians_and_count_ties(self):
        rows = self.rows + group("b", -.25, 0, -.5) + group("c", 0, -.5, -.5)
        self.write(rows[::2] + rows[1::2])
        fields, pairs = summarize_signals(self.source)
        review = fields[0]
        self.assertEqual(review["median"], 0)
        self.assertEqual(review["groups"], 3)
        for sign in ("positive", "negative", "zero"):
            self.assertEqual(review[f"{sign}_fraction"], 1 / 3)
        room, meeting = pairs
        self.assertEqual(room["comparison"], "review - room")
        self.assertEqual(room["zero_fraction"], 1 / 3)
        self.assertEqual(room["positive_fraction"], 1 / 3)
        self.assertEqual(meeting["median"], .25)  # Difference of medians would be .5.
        self.assertEqual(meeting["positive_fraction"], 2 / 3)

    def test_bad_inputs(self):
        for bad in ([], self.rows[1:], self.rows * 2, self.rows + group("b", 0, 0, 0)[:2]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.write(bad)
                summarize_signals(self.source)
        for change in (dict(delta=0), dict(delta=float("nan")), dict(field="foo"),
                       dict(group=""), dict(linked="1.25"), dict(fixed=True),
                       dict(linked=2.5, delta=1.5)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.write([dict(self.rows[0], **change), *self.rows[1:]])
                summarize_signals(self.source)

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "requires report extra")
    def test_single_group_exports(self):
        self.write(self.rows)
        output = build_report(self.source, self.source.parent / "report")
        for name, count in (("teacher-fields", 3), ("teacher-paired", 2)):
            with (output / f"{name}.csv").open(encoding="utf-8", newline="") as fp:
                rows = list(csv.DictReader(fp))
            self.assertEqual(len(rows), count)
            self.assertEqual(rows[0]["q1"], rows[0]["q3"])
        for ext in ("svg", "png"):
            self.assertGreater((output / f"teacher-signals.{ext}").stat().st_size, 1000)
