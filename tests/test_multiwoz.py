"""Offline tests for the adapted MultiWOZ diagnostic."""

import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from deltakd import multiwoz as mw


def dialogue(day="monday", request="Keep the same day.", **extra):
    def assistant(text, **book):
        return {"text": text, "metadata": {"hotel": {"book": book}}}

    return {"log": [
        {"text": "A hotel on Monday."},
        assistant("Is that still right?", day="monday"),
        {"text": request},
        assistant("NEVER SHOW THIS", day=day, **extra),
    ]}


def fake_archive():
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as z:
        z.writestr("MULTIWOZ2.4/data.json", json.dumps({
            "val": dialogue("tuesday", "Try Tuesday."),
            "edit": dialogue("sunday", "Try Sunday."),
            "same": dialogue(),
        }))
        z.writestr("MULTIWOZ2.4/valListFile.json", "val\n")
        z.writestr("MULTIWOZ2.4/testListFile.json", "edit\nsame\n")
    return data.getvalue()


class TransferTests(unittest.TestCase):
    @patch.object(mw, "archive_bytes", side_effect=fake_archive)
    def test_stable_balanced_sample_and_labels(self, _):
        rows = mw.build("test")
        self.assertEqual(rows, mw.build("test", 2))
        self.assertEqual(rows[:1], mw.build("test", 1))
        self.assertEqual([r["changed"] for r in rows], [False, True])
        self.assertEqual({r["group"] for r in mw.build("validation")}, {"val"})
        for row, target in zip(rows, ("monday", "sunday")):
            self.assertEqual(row["benchmark"], "multiwoz")
            self.assertIn(f"{row['gold']}) {target}\n", row["prompt"])
            self.assertNotIn("NEVER SHOW THIS", row["prompt"])
        self.assertIn("tuesday", rows[0]["prompt"])
        self.assertNotIn("sunday", rows[0]["prompt"])

    def test_skip_unsafe_or_ambiguous_rows(self):
        vocab = {"hotel.day": ["monday", "sunday"]}
        for record in (dialogue("sunday", people="2"), dialogue(""),
                       dialogue("sunday|tuesday"), dialogue(request="12 Main Street"),
                       dialogue(request="Call 01234567890")):
            with self.subTest(record=record):
                self.assertEqual(list(mw.examples("one", record["log"], "test", vocab)), [])

    def test_reject_corrupt_cache_offline(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.zip"
            path.write_bytes(b"invalid")
            with patch.object(mw, "SIZE", 7), self.assertRaisesRegex(ValueError, "integrity"):
                mw.archive_bytes(path)


if __name__ == "__main__":
    unittest.main()
