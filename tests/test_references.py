"""Only temporary, synthetic prediction exports are used by these tests."""

import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from deltakd import references, robust_audit
from tests.test_robust_report import predict, questions


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf8")


def synthetic_probe(root, rows):
    """Create separate model runs, including A/B ties and reversed file order."""
    data = root.parent / "robust" / "data" / "heldout.jsonl"
    data.parent.mkdir(parents=True)
    write_rows(data, rows)
    digest = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    for name, method, model in (("untuned", "base", robust_audit.STUDENT),
                                ("large", "teacher", robust_audit.TEACHER)):
        path = root / "results" / name
        path.mkdir(parents=True)
        config = dict(method=method, seed=42, eval_batch=40, adapter=None)
        meta = dict(model=model[0], revision=model[1], completed=True, train_rows=0,
                    eval_rows=len(rows), hash=digest, config=config)
        (path / "manifest.json").write_text(json.dumps(meta), encoding="utf8")
        predictions = []
        for row in rows:
            failed = method == "base" and (
                (row["benchmark"] == "copa" and row["gold"] == "B")
                or (row.get("pair_id") == "pair-0" and row["family"] == "test-0"
                    and row["reversed"])
            )
            item = predict(row, method, 42, failed)
            a = item["pred"] == "A"
            predictions.append(dict(item, logits=[0, 0 if a else 1000], p_a=0.5 if a else 0))
        write_rows(path / "predictions.jsonl",
                   predictions[::-1] if method == "base" else predictions)
    return data


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / "probe"
        self.output = self.root / "report"
        rows = questions(n=2, copa=100)
        self.data = synthetic_probe(self.root, rows)
        self.enterContext(patch.multiple(robust_audit, HELDOUT=len(rows),
                                         INPUTS={"heldout": references._sha(self.data)}))
        self.enterContext(patch.object(references, "_SCHEDULES", 2))
        self.teacher = self.root / "results" / "large"
        self.summary = self.root.parent / "robust" / "report" / "summary.csv"

    def report(self):
        return references.build_report(self.root, draws=100)

    def test_scores_provenance_and_read_only_summary(self):
        self.summary.parent.mkdir()
        self.summary.write_text("method,seeds,schedules,review_pass\n"
                                "bridge,3,2,0.75\nconsistency,3,2,0.5\n", encoding="utf8")
        original = self.summary.read_bytes()
        report = self.report()
        self.assertEqual(self.summary.read_bytes(), original)
        self.assertEqual({p.name for p in self.output.iterdir()},
                         {"references.csv", "reference_families.csv"})
        base, teacher = report["references"]
        self.assertEqual((base["method"], teacher["method"]), ("base", "teacher"))
        self.assertAlmostEqual(base["review_pass"], 11 / 12)
        self.assertAlmostEqual(base["order_flip"], 1 / 12)
        self.assertAlmostEqual(base["review_accuracy"], 23 / 24)
        self.assertEqual((base["full_pass"], base["copa_accuracy"]), (1, 0.5))
        self.assertEqual((teacher["review_pass"], teacher["copa_accuracy"]), (1, 1))
        self.assertEqual(base["copa_items"], 100)
        self.assertAlmostEqual(base["bridge_minus_reference"], 0.75 - 11 / 12)
        self.assertEqual(teacher["consistency_minus_reference"], -0.5)
        self.assertEqual(base["input_sha256"], references._sha(self.data))
        self.assertEqual(teacher["predictions_sha256"],
                         references._sha(self.teacher / "predictions.jsonl"))
        self.assertEqual(teacher["manifest_sha256"],
                         references._sha(self.teacher / "manifest.json"))
        with (self.output / "references.csv").open(encoding="utf8", newline="") as fp:
            rows = list(csv.DictReader(fp))
        self.assertEqual(len(rows), 2)
        self.assertNotIn("prompt", rows[0])
        self.assertNotIn(str(self.root), str(rows))
        styles = report["reference_families"]
        self.assertEqual(len(styles), 12)
        lookup = {(r["method"], r["family"]): r["review_pass"] for r in styles}
        self.assertEqual(lookup["base", "test-0"], 0.5)
        self.assertEqual(lookup["teacher", "test-0"], 1)

    def test_summary_is_optional(self):
        report = self.report()
        self.assertIsNone(report["references"][0]["bridge_minus_reference"])
        self.assertFalse(self.summary.exists())

    def test_ignores_only_separate_swapped_extraction(self):
        swapped = self.root / "results" / "swapped"
        swapped.mkdir()
        for name in ("manifest.json", "predictions.jsonl", "steps.jsonl"):
            (swapped / name).write_text("separate extraction", encoding="utf8")
        refs = self.report()["references"]
        self.assertEqual([row["method"] for row in refs], ["base", "teacher"])
        self.assertEqual((swapped / "manifest.json").read_text(), "separate extraction")
        other = swapped.with_name("swapped-copy")
        other.mkdir()
        (other / "manifest.json").write_text("{}", encoding="utf8")
        with self.assertRaisesRegex(ValueError, "unexpected reference"):
            self.report()

    def test_exact_input_bytes(self):
        with self.data.open("ab") as fp:
            fp.write(b"\n")
        with self.assertRaisesRegex(ValueError, "Input bytes changed"):
            self.report()
        self.assertFalse(self.output.exists())

    def test_rejects_different_model_settings_or_training(self):
        path = self.teacher / "manifest.json"
        meta = references._load(path)
        bad = [dict(model=robust_audit.STUDENT[0]), dict(revision="different"), dict(steps=1),
               dict(skipped=1), dict(train_rows=1), dict(eval_rows=1), dict(hash="wrong"),
               dict(completed=False), dict(adapter_sha256="x"), dict(training_s=1)]
        for change in (dict(seed=17), dict(method="base"), dict(adapter="adapter"),
                       dict(eval_batch=20)):
            bad.append(dict(config={**meta["config"], **change}))
        for change in bad:
            path.write_text(json.dumps({**meta, **change}), encoding="utf8")
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.report()
        self.assertFalse(self.output.exists())

    def test_rejects_changed_or_incomplete_predictions(self):
        path = self.teacher / "predictions.jsonl"
        rows = references._read(path)
        first = rows[0]
        flipped = "B" if first["gold"] == "A" else "A"
        changes = [dict(id=rows[1]["id"]), dict(prompt="changed"), dict(pair_id="other"),
                   dict(gold=flipped), dict(pred=flipped), dict(p_a=0.7), dict(logits=[0, None]),
                   dict(method="base"), dict(seed=17)]
        for change in changes:
            write_rows(path, [dict(first, **change), *rows[1:]])
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.report()
        write_rows(path, rows[:-1])
        with self.assertRaisesRegex(ValueError, "Missing or extra"):
            self.report()
        self.assertFalse(self.output.exists())

    def test_rejects_training_log_or_missing_run(self):
        (self.teacher / "steps.jsonl").write_text("{}\n", encoding="utf8")
        with self.assertRaisesRegex(ValueError, "training log"):
            self.report()
        (self.teacher / "predictions.jsonl").unlink()
        with self.assertRaisesRegex(ValueError, "Missing"):
            self.report()
        self.assertFalse(self.output.exists())
