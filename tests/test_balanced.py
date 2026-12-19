"""Offline checks with invented pairs and an in-memory CSV."""

import csv
import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from deltakd import balanced


def sample(i):
    original = {
        "id": str(i), "label": "0", "question": "cause", "mirrored": "False",
        "premise": f"Stage {i} went dark.", "choice1": f"Cut power {i}.",
        "choice2": f"Restored power {i}.",
    }
    companion = {
        **original, "id": str(i + 1000), "mirrored": "True",
        "premise": f"Stage {i} lit up.", "choice1": " " + original["choice2"],
        "choice2": original["choice1"],
    }
    return original, companion


class BalancedTests(unittest.TestCase):
    def test_gold_follows_text_when_options_are_reversed(self):
        a, b = balanced.matched_pair(*sample(1))
        self.assertEqual(a["group"], b["group"])
        self.assertEqual(a["options"], b["options"])
        self.assertEqual((a["gold"], b["gold"]), ("A", "B"))
        self.assertEqual(a["prompt"].splitlines()[1:], b["prompt"].splitlines()[1:])
        self.assertIn("B. Restored power 1.", b["prompt"])
        self.assertNotIn("companion", b["prompt"])

    def test_invalid_pair_fails_closed(self):
        a, b = sample(1)
        for change in ({"id": "1002"}, {"label": "1"}, {"label": "-1"},
                       {"premise": a["premise"]}, {"question": "effect"},
                       {"choice1": "Other answer."}, {"mirrored": "False"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                balanced.matched_pair(a, {**b, **change})

    def test_previous_examples_and_contradictory_pair_excluded(self):
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=sample(1)[0].keys())
        writer.writeheader()
        for i in range(1, 501):
            a, b = sample(i)
            if i == 381:
                b["premise"] = a["premise"]
            writer.writerows((a, b))
        data = buffer.getvalue().encode()
        previous = [balanced.matched_pair(*sample(i))[0]["prompt"] for i in range(401, 501)]
        rows = balanced.records(data, previous)
        self.assertEqual(len({r["id"] for r in rows}), 798)
        self.assertEqual({r["source_id"] for r in rows},
                         {i + j for i in range(1, 401) if i != 381 for j in (0, 1000)})
        with self.assertRaisesRegex(ValueError, "overlap"):
            balanced.records(data, previous[1:] + [rows[0]["prompt"]])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            balanced.records(data + data.splitlines()[1], previous)

    def test_cache_is_verified_and_never_replaced(self):
        blob = b"sample data"
        with tempfile.TemporaryDirectory() as tmp, patch.object(balanced, "SIZE", len(blob)), \
                patch.object(balanced, "SHA256", hashlib.sha256(blob).hexdigest()), \
                patch.object(balanced, "urlopen", return_value=io.BytesIO(blob)) as get:
            path = Path(tmp) / "source.csv"
            self.assertEqual(balanced.source_bytes(path), blob)
            self.assertEqual(balanced.source_bytes(path), blob)
            path.write_bytes(blob[::-1])
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                balanced.source_bytes(path)
            self.assertEqual(path.read_bytes(), blob[::-1])
            get.assert_called_once()


if __name__ == "__main__":
    unittest.main()
