import csv
import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from deltakd.curves import build_curves


class CurveTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.output = self.root / "out"

    def manifest(self, folder, method, seed=42, adapter=None, **extra):
        run = self.root / "secret-folder" / folder
        run.mkdir(parents=True)
        cfg = dict(method=method, seed=seed, adapter=adapter, session="secret-session",
                   eval_batch=24, data="/secret-data")
        manifest = {"config": cfg, "completed": True, "train_rows": 12, "eval_rows": 8,
                    "evaluation_s": 0.4, "gpu": "Tesla T4", "peak_allocated_mib": 50,
                    "hash": "abcd", **extra}
        (run / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return run

    def records(self, name):
        with (self.output / name).open(encoding="utf-8", newline="") as fp:
            return list(csv.DictReader(fp))

    def test_stages_timing_samples_and_privacy(self):
        teacher = self.manifest("ref", "teacher", teacher_cache_s=1.2)
        self.manifest("base", "base")
        self.manifest("final/sft", "sft", adapter="/secret/path", adapter_sha256="abc")
        self.manifest("final/teacher", "teacher", train_rows=0)
        (teacher / "teacher.pt").write_bytes(b"abc")
        telemetry = [
            dict(name="secret-session", cpu_pct=30, ram_used_gib=3, gpus=[]),
            dict(name="secret-session", cpu_pct=60, ram_used_gib=2,
                 gpus=[dict(used_mib=200, util_pct=75, total_mib=8000)]),
        ]
        (teacher / "telemetry.jsonl").write_text(
            "\n".join(map(json.dumps, telemetry)), encoding="utf-8"
        )
        build_curves(self.root, self.output)
        runs = self.records("runs.csv")
        self.assertEqual(len(runs), 4)
        self.assertEqual(self.records("steps.csv"), [])
        self.assertEqual(sum(r["stage"] == "evaluation" for r in runs), 2)
        cache, = [r for r in runs if r["stage"] == "teacher extraction"]
        self.assertEqual(float(cache["eval_ms_per_query"]), 50)
        self.assertEqual(int(cache["peak_allocated_mib"]), 50)
        self.assertEqual(int(cache["teacher_cache_bytes"]), 3)
        self.assertEqual(float(cache["gpu_sample_max_mib"]), 200)
        self.assertEqual(float(cache["cpu_sample_mean_pct"]), 45)
        self.assertEqual(cache["manifest_sha256"],
                         hashlib.sha256((teacher / "manifest.json").read_bytes()).hexdigest())
        final, = [r for r in runs if r["stage"] == "adapter evaluation"]
        self.assertEqual(final["training_s"], "")
        self.assertEqual(final["adapter_sha256"], "abc")
        for path in self.output.iterdir():
            self.assertNotIn(b"secret", path.read_bytes())

    def test_training_windows_reset_per_run(self):
        for seed in (1, 2):
            run = self.manifest(f"fit/{seed}", "delta", seed, training_s=4.5, steps=11)
            rows = [dict(step=i, ce=seed * i, ids=[1, 2, 3, 4], skipped=(i == 3),
                         prompt="secret prompt", elapsed_s=i / 3) for i in range(1, 12)]
            (run / "steps.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
        build_curves(self.root, self.output)
        steps = self.records("steps.csv")
        self.assertEqual(len(steps), 22)
        self.assertNotIn("prompt", steps[0])
        self.assertNotIn("aligned_js", steps[0])
        self.assertNotIn("relative_loss", steps[0])
        self.assertEqual(float(steps[10]["ce_mean_10"]), 6.5)
        self.assertEqual(float(steps[11]["ce_mean_10"]), 2)
        self.assertEqual(self.records("runs.csv")[0]["skipped"], "1")
        if importlib.util.find_spec("matplotlib"):
            for seed in (1, 2):
                for ext in ("png", "svg"):
                    path = self.output / f"curves-seed-{seed}.{ext}"
                    self.assertGreater(path.stat().st_size, 1000)

    def test_paired_methods_and_optional_losses(self):
        methods = ["plain", "mirror", "consistency", "bridge", "permuted"]
        for method in reversed(methods):
            run = self.manifest(method, method, steps=12)
            js = 0.02 if method in ("consistency", "bridge", "permuted") else 0
            relative = 0.5 if method in ("bridge", "permuted") else 0
            rows = [dict(step=i, ce=1 / i, ids=[1, 2], aligned_js=js, relative_loss=relative,
                         loss=1 / i + 10 * js + relative) for i in range(1, 13)]
            (run / "steps.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
        legacy = self.manifest("legacy", "sft", seed=73, steps=1, completed=False)
        (legacy / "steps.jsonl").write_text('{"step":1,"ce":0.2,"ids":[1]}', encoding="utf-8")

        build_curves(self.root, self.output)
        steps = self.records("steps.csv")
        self.assertEqual([r["method"] for r in steps[:-1:12]], methods)
        self.assertEqual([r["aligned_js"] for r in steps[::12]], ["0", "0", "0.02", "0.02", "0.02", ""])
        self.assertEqual([r["relative_loss"] for r in steps[::12]], ["0", "0", "0", "0.5", "0.5", ""])
        self.assertEqual(steps[0]["ce_mean_10"], steps[36]["ce_mean_10"])
        if importlib.util.find_spec("matplotlib"):
            svg = (self.output / "curves-seed-42.svg").read_text(encoding="utf-8")
            for label in [m.title() for m in methods] + ["Aligned JS", "Relative loss"]:
                self.assertIn(label, svg)
            self.assertGreater((self.output / "curves-seed-42.png").stat().st_size, 1000)

    def test_missing_steps_rejected(self):
        self.manifest("run", "sft", steps=1)
        with self.assertRaisesRegex(ValueError, "Step log differs"):
            build_curves(self.root, self.output)

    def test_incomplete_run_is_labeled(self):
        self.manifest("fit", "sft", completed=False, evaluation_s=None)
        report = build_curves(self.root, self.output)
        self.assertIn("incomplete", report.read_text(encoding="utf-8"))
        self.assertEqual(self.records("runs.csv")[0]["eval_ms_per_query"], "")
