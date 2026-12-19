"""Offline checks for frozen adapter scoring and contrast-level uncertainty."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from deltakd import transfer_report as report
from deltakd.robust_audit import STUDENT


def write(path, rows):
    path.write_bytes("".join(json.dumps(row) + "\n" for row in rows).encode())


def items():
    return [
        dict(id=f"pair-{i}-{role}", group=f"pair-{i}", benchmark="balanced", split="test",
             field="choice", question="effect", role=role, source_id=i + offset,
             options=["wet", "dry"], prompt=f"Question {i} {role}", gold=gold)
        for i in (1, 2)
        for role, offset, gold in (("original", 0, "A"), ("companion", 1000, "B"))
    ]


class TransferReportTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "transfer"
        self.data = self.root / "data" / "balanced.jsonl"
        self.data.parent.mkdir(parents=True)
        rows = items()
        write(self.data, rows)
        self.enterContext(patch.multiple(
            report, INPUT_SHA256=report._sha(self.data), PAIR_COUNT=2,
        ))
        fingerprint = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
        self.results = self.root / "results"
        models = {}
        for method, seeds in report.ARMS.items():
            for seed in seeds:
                folder = self.results / method / str(seed)
                folder.mkdir(parents=True)
                cfg = dict(method=method, seed=seed, adapter=None, layer=21, eval_batch=48)
                meta = dict(config=cfg, model=STUDENT[0], revision=STUDENT[1], hash=fingerprint,
                            completed=True, train_rows=0, eval_rows=4)
                if method != "base":
                    cfg["adapter"] = "trained/adapter"
                    key = f"{seed}/{method}"
                    digest = hashlib.sha256(key.encode()).hexdigest()
                    meta["adapter_sha256"] = digest
                    models[key] = dict(model=STUDENT[0], revision=STUDENT[1], layer=21,
                                       eval_batch=48, adapter_sha256=digest)
                (folder / "manifest.json").write_text(json.dumps(meta), encoding="utf8")
                predictions = []
                # The first pair always passes. Only Bridge seed 17 passes the second.
                for i, row in enumerate(rows):
                    pred = row["gold"] if i != 3 or (method, seed) == ("bridge", 17) else "A"
                    a = pred == "A"
                    predictions.append(dict(row, method=method, seed=seed, pred=pred,
                                            p_a=.5 if a else 0, logits=[0, 0 if a else 1000]))
                if seed == 17:
                    predictions.reverse()
                write(folder / "predictions.jsonl", predictions)
        lock = self.root.parent / "robust/report/frozen.json"
        lock.parent.mkdir(parents=True)
        lock.write_text(json.dumps(dict(models=models)), encoding="utf8")

    def test_scores_and_paired_seed_averages(self):
        tables = report.build_report(self.root, draws=1000)
        self.assertEqual((len(tables["seeds"]), len(tables["pairs"])), (16, 32))
        scores = {row["method"]: row for row in tables["summary"]}
        self.assertEqual(scores["base"]["seeds"], 1)
        self.assertEqual(scores["base"]["pair_accuracy"], .5)
        self.assertEqual(scores["base"]["accuracy"], .75)
        self.assertAlmostEqual(scores["bridge"]["pair_accuracy"], 2 / 3)
        self.assertAlmostEqual(scores["bridge"]["accuracy"], 5 / 6)
        contrasts = {(r["method"], r["baseline"]): r for r in tables["contrasts"]}
        self.assertEqual(len(contrasts), 6)
        for baseline in ("base", "consistency"):
            row = contrasts["bridge", baseline]
            self.assertAlmostEqual(row["difference"], 1 / 6)
            self.assertEqual(row["ci95_low"], 0)
            self.assertAlmostEqual(row["ci95_high"], 1 / 3)
        for key in tables:
            self.assertTrue((self.root / "report" / f"{key}.csv").is_file())
        text = (self.root / "report/report.md").read_text(encoding="utf8")
        self.assertIn("training split", text)
        self.assertIn("CC BY 4.0", text)

    def test_frozen_weights_batch_and_training_checks(self):
        path = self.results / "bridge/17/manifest.json"
        original = report._load(path)
        for changed in (dict(adapter_sha256="0" * 64), dict(steps=1), dict(train_rows=1),
                        dict(hash="wrong"), dict(revision="different"),
                        dict(config=dict(original["config"], eval_batch=24))):
            with self.subTest(change=changed), self.assertRaises(ValueError):
                path.write_text(json.dumps(dict(original, **changed)), encoding="utf8")
                report.build_report(self.root, draws=20)
        self.assertFalse((self.root / "report").exists())

    def test_must_have_exactly_one_unadapted_run(self):
        path = self.results / "base/42/manifest.json"
        meta = report._load(path)
        meta["config"]["adapter"] = "unexpected"
        path.write_text(json.dumps(meta), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "no adapter"):
            report.build_report(self.root, draws=20)
        path.unlink()
        path.with_name("predictions.jsonl").unlink()
        with self.assertRaisesRegex(ValueError, "Missing transfer"):
            report.build_report(self.root, draws=20)

    def test_checks_item_ids_logits_and_source(self):
        path = self.results / "mirror/42/predictions.jsonl"
        rows = report._read(path)
        for change in (dict(id=rows[1]["id"]), dict(p_a=.8), dict(prompt="wrong")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                write(path, [dict(rows[0], **change)] + rows[1:])
                report.build_report(self.root, draws=20)
        write(self.data, items()[:-1])
        with self.assertRaisesRegex(ValueError, "bytes changed"):
            report.build_report(self.root, draws=20)
        with (patch.object(report, "INPUT_SHA256", report._sha(self.data)),
              self.assertRaisesRegex(ValueError, "Missing contrast")):
            report._dataset(self.data)
