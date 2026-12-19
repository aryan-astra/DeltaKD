import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path

from deltakd.audit import audit
from deltakd.schedules import generate


def write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf8")


class AuditTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.run = self.root / "private" / "nested"
        self.run.mkdir(parents=True)
        self.path = self.run / "predictions.jsonl"
        self.rows = generate(n_train=1, n_val=1, n_test=0)
        write(self.root / "development.jsonl", self.rows)
        self.pred = [dict(r, method="new_method", seed=9, p_a=0.5, logits=[0, 0], pred="A")
                     for r in self.rows if r["split"] != "train"]
        write(self.path, self.pred)

    def check(self):
        return audit(self.root, self.root)

    def test_nested_and_anonymous(self):
        self.pred[0].update(logits=[-1000, 1000], pred="B", p_a=0)
        write(self.path, self.pred)
        report = self.check()
        self.assertEqual(report["rows"], 12)
        for private in ("private", "prompt", self.pred[0]["id"], "new_method"):
            self.assertNotIn(private, json.dumps(report))

    def test_modified_row(self):
        for patch in (dict(pred="B"), dict(p_a=0.50002), dict(p_a=float("nan")),
                      dict(logits=[0, float("inf")]), dict(prompt="different"),
                      dict(gold="B" if self.pred[0]["gold"] == "A" else "A"), dict(seed=8)):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                write(self.path, [dict(self.pred[0], **patch)] + self.pred[1:])
                self.check()

    def test_missing_or_duplicate(self):
        for records in (self.pred[:-1], self.pred + self.pred[:1]):
            write(self.path, records)
            with self.assertRaises(ValueError):
                self.check()
        write(self.path, self.pred)
        write(self.root / "predictions.jsonl", self.pred)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.check()

    def test_hash_and_teacher_coverage(self):
        manifest = self.run / "manifest.json"
        manifest.write_text('{"hash":"incorrect"}', encoding="utf8")
        with self.assertRaisesRegex(ValueError, "hash"):
            self.check()
        digest = hashlib.sha256(json.dumps(self.rows, sort_keys=True).encode()).hexdigest()
        manifest.write_text(json.dumps(dict(hash=digest, teacher_cache_s=1)), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "coverage"):
            self.check()
        write(self.path, [dict(r, method="new_method", seed=9, p_a=.5, logits=[0, 0], pred="A")
                          for r in self.rows])
        self.assertEqual(self.check()["rows"], 24)

    def test_step_integrity(self):
        log = self.run / "steps.jsonl"
        step = dict(step=1, epoch=1, ids=list(range(12)), skipped=False, ce=1, auxiliary=0,
                    loss=1, gradient_norm=0.5, lr=0.01, elapsed_s=1)
        write(log, [step])
        self.assertEqual(self.check()["runs"][0]["steps"], 1)
        for change in (dict(ids=list(range(8))), dict(ids=list(reversed(range(12)))),
                       dict(ids=[0] * 12), dict(step=2), dict(loss=float("nan"))):
            with self.subTest(change=change), self.assertRaises(ValueError):
                write(log, [dict(step, **change)])
                self.check()

    def _training_run(self, method, scale):
        write(self.path, [dict(r, method=method) for r in self.pred])
        manifest = dict(steps=1, normalizer=scale, config=dict(method=method, layer=21))
        (self.run / "manifest.json").write_text(json.dumps(manifest), encoding="utf8")
        write(self.run / "steps.jsonl", [
            dict(step=1, epoch=1, ids=list(range(12)), skipped=False, ce=1, auxiliary=0,
                 loss=1, gradient_norm=0.5, lr=0.01, elapsed_s=1)
        ])

    def _signals(self, pairs):
        teacher = self.root / "teacher"
        teacher.mkdir(exist_ok=True)
        write(teacher / "signals.jsonl", [
            dict(group=r["group"], field=r["field"], linked=a, fixed=b, delta=a-b)
            for r, (a, b) in zip(self.rows[:12:4], pairs)
        ])

    def test_gap_and_distance_normalizers(self):
        self._signals([(0.03, 0.01), (0.02, 0.05), (0.04, 0.04)])
        gap = math.sqrt((.02**2 + .03**2) / 3)
        raw = math.sqrt((.03**2 + .01**2 + .02**2 + .05**2 + 2 * .04**2) / 6)
        for method in ("delta", "shuffled", "focused", "distances"):
            with self.subTest(method=method):
                right, wrong = (raw, gap) if method == "distances" else (gap, raw)
                self._training_run(method, right * 1.000005)
                self.assertTrue(self.check()["ok"])
                self._training_run(method, wrong)
                with self.assertRaisesRegex(ValueError, "normalizer mismatch"):
                    self.check()

    def test_normalizer_floor_and_partial_results(self):
        self._training_run("focused", 0.001)
        self.assertTrue(self.check()["ok"])  # No teacher files in a partial export.
        self._signals([(0.004, 0.003)] * 3)
        with self.assertRaisesRegex(ValueError, "normalizer mismatch"):
            self.check()
        self._training_run("focused", 0.01)
        self.assertTrue(self.check()["ok"])
        self._training_run("distances", 0.01)
        self.assertTrue(self.check()["ok"])
        (self.run / "steps.jsonl").unlink()
        (self.run / "manifest.json").write_text('{"config":{"method":"distances"}}',
                                                 encoding="utf8")
        self.assertTrue(self.check()["ok"])  # Frozen inference has no training scale.


if __name__ == "__main__":
    unittest.main()
