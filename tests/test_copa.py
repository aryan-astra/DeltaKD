"""Offline tests using invented examples, independent of the COPA download."""

import hashlib
import io
import json
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from deltakd import copa


def sample(idx):
    return {
        "idx": idx,
        "question": "cause" if idx % 2 == 0 else "effect",
        "premise": "The stage went dark.",
        "choice1": "I cut the power.",
        "choice2": "I reached for a torch.",
        "label": idx % 2,
    }


def read_fixture(indices):
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as archive:
        archive.writestr("COPA/test.jsonl", "unlabeled")
        archive.writestr("COPA/train.jsonl", "unused")
        archive.writestr("COPA/val.jsonl", "\n".join(json.dumps(sample(i)) for i in indices))
    content = buffer.getvalue()
    with patch.object(copa, "SHA256", hashlib.sha256(content).hexdigest()):
        return copa.validation_records(content)


class CopaTests(unittest.TestCase):
    def test_validation_only_and_choice_mapping(self):
        rows = read_fixture(range(100))
        self.assertEqual(len(rows), 100)
        self.assertEqual(len({row["group"] for row in rows}), 100)
        self.assertEqual(len({row["id"] for row in rows}), 100)
        for idx, row in enumerate(rows):
            self.assertIsInstance(row["id"], str)
            self.assertEqual(row["group"], row["id"])
            self.assertEqual(row["field"], "choice")
            self.assertEqual(row["benchmark"], "copa")
            self.assertEqual(row["split"], "validation")
            self.assertEqual(row["gold"], "B" if idx % 2 else "A")
            self.assertIn("effect" if idx % 2 else "cause", row["prompt"])
            self.assertIn("A. I cut the power.\nB. I reached for a torch.", row["prompt"])
            self.assertIn("single letter", row["prompt"])

    def test_reject_unverified_archive_before_parsing(self):
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            copa.validation_records(b"not the official archive")

    def test_reject_incomplete_or_duplicate_ids(self):
        for ids in (range(99), [*range(99), 98]):
            with self.assertRaisesRegex(ValueError, "indices"):
                read_fixture(ids)

    def test_reject_bad_direction_or_label(self):
        for bad in ({"question": "either"}, {"label": -1}, {"label": True}):
            with self.assertRaises(ValueError):
                copa.format_item({**sample(0), **bad})
