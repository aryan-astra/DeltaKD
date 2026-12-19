import csv
import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from deltakd import calibration
from deltakd.robust_data import _render
from deltakd.robust_inputs import swap
from deltakd.schedules import generate


def example(gold, d):
    return dict(split="validation", benchmark="schedule", field="review",
                logits=[d, 0.0], gold=gold)


def reviews(split):
    """Synthetic study-shaped prompts. Do not read any experiment files."""
    n = 16 if split == "validation" else 64
    source = generate(seed=3222, n_train=0, n_val=0, n_test=n)
    for i in range(n):
        group = source[12 * i:12 * (i + 1)]
        for style in range(2 if split == "validation" else 6):
            for row in _render(group, split, f"case-{i}", style):
                if row["field"] != "review":
                    continue
                if split == "validation":
                    yield row
                else:
                    yield dict(row, reversed=False)
                    yield dict(swap(row), reversed=True, id=row["id"] + "-reversed")


def biased_prediction(row):
    # A constant preference for A overwhelms the semantic signal on every question.
    d = 2.0 + (1 if row["gold"] == "A" else -1)
    return dict(row, method="plain", seed=17, pred="A", logits=[d, 0.0], p_a=1 / (1 + math.exp(-d)))


class CalibrationTests(unittest.TestCase):
    def test_offset_minimizes_penalized_mean(self):
        rows = [example("A", 3), example("B", 1)]
        b = calibration.fit_offset(rows)
        self.assertLess(b, -1)
        gradient = (1 / (1 + math.exp(-3 - b)) + 1 / (1 + math.exp(-1 - b)) - 1) / 2
        self.assertAlmostEqual(gradient + 0.01 * b, 0, places=12)
        self.assertAlmostEqual(b, calibration.fit_offset(rows * 17))
        self.assertEqual(calibration.fit_offset([example("A", 1000), example("B", -1000)]), 0)

    def test_refuse_test_rows_and_bad_scores(self):
        for changes in (dict(split="test"), dict(field="meeting"), dict(reversed=True),
                        dict(logits=[float("nan"), 0]), dict(gold="other")):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                calibration.fit_offset([dict(example("A", 1), **changes)])

    def test_single_pass_and_reversal_tie(self):
        panel = {}
        for r in reviews("test"):
            panel[r["rule"], r["action"], r["reversed"]] = biased_prediction(r)
            if len(panel) == 8:
                break
        scores = calibration._panel_scores(panel, -2)
        self.assertEqual(scores["raw_pass4"], 0)
        self.assertEqual(scores["raw_flip"], 1)
        self.assertEqual(scores["calibrated_pass4"], 1)
        self.assertEqual(scores["calibrated_pass8"], 1)
        self.assertEqual(scores["calibrated_flip"], 0)
        self.assertEqual(scores["symmetrized_pass4"], 1)
        for gold in ("A", "B"):
            r, a, _ = next(k for k, v in panel.items() if v["gold"] == gold and not k[-1])
            original = panel[r, a, False]
            reversed_row = panel[r, a, True]
            saved = reversed_row["logits"]
            reversed_row["logits"] = original["logits"]
            tied = calibration._panel_scores(panel, -2)
            self.assertEqual(tied["symmetrized_pass4"], int(gold == "A"))
            self.assertEqual(tied["symmetrized_tie_rate"], 0.25)
            self.assertEqual(tied["calibrated_pass4"], 0.5)
            self.assertEqual(tied["calibrated_flip"], 0.25)
            reversed_row["logits"] = saved
        panel.popitem()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            calibration._panel_scores(panel, -2)

    def study(self, root, final):
        source = root / "results"
        folder = source / "final" / "test_plain" if final else source / "fit" / "plain"
        folder.mkdir(parents=True)
        cfg = {"method": "plain", "seed": 17, "adapter": "fit/plain/adapter" if final else None}
        manifest = dict(config=cfg, completed=True)
        if final:
            manifest["adapter_sha256"] = hashlib.sha256(b"weights").hexdigest()
        else:
            (folder / "steps.jsonl").touch()
            (folder / "adapter").mkdir()
            (folder / "adapter" / "adapter_model.safetensors").write_bytes(b"weights")
        (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf8")
        rows = reviews("test" if final else "validation")
        with (folder / "predictions.jsonl").open("w", encoding="utf8") as stream:
            for row in rows:
                stream.write(json.dumps(biased_prediction(row)) + "\n")
        return folder

    @patch.object(calibration, "METHODS", ("plain",))
    @patch.object(calibration, "SEEDS", (17,))
    def test_lock_validate_score_and_detect_tampering(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.study(root, False)
            lock = calibration.run(root)
            frozen = lock.read_bytes()
            self.assertEqual(calibration.run(root), lock)
            self.assertEqual(lock.read_bytes(), frozen)
            final = self.study(root, True)
            with self.assertRaisesRegex(ValueError, "after evaluation"):
                calibration.run(root)
            output = calibration.run(root, final=True)
            self.assertIn("Exploratory", output.read_text(encoding="utf8"))
            self.assertEqual(lock.read_bytes(), frozen)
            for table, n in (("methods", 1), ("seeds", 1), ("pairs", 64)):
                with (output.parent / f"calibration-{table}.csv").open(encoding="utf8") as stream:
                    data = list(csv.DictReader(stream))
                self.assertEqual(len(data), n)
                self.assertEqual(float(data[0]["calibrated_pass8"]), 1)
                self.assertEqual(float(data[0]["symmetrized_pass4"]), 1)
                self.assertEqual(float(data[0]["raw_flip"]), 1)
            manifest = final / "manifest.json"
            info = json.loads(manifest.read_bytes())
            info["adapter_sha256"] = "another adapter"
            manifest.write_text(json.dumps(info), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "Inference adapter"):
                calibration.run(root, final=True)
            changed = json.loads(frozen)
            changed["offsets"]["plain/17"]["b"] = 0
            lock.write_text(json.dumps(changed), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "lock"):
                calibration.run(root, final=True)

    def test_no_partial_lock(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.study(root, False)
            with self.assertRaisesRegex(ValueError, "Missing adapters"):
                calibration.run(root)
            self.assertFalse((root / "report" / "calibration.json").exists())


if __name__ == "__main__":
    unittest.main()
