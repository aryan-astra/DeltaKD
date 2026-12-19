"""Exercise the full freeze and inference audit using tiny offline run exports."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from deltakd import robust_audit as audit


def write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf8")


def examples(mirror):
    rows = []
    for pair in range(4):
        for style in range(2):
            options = ["09:00", "10:00"]
            if style and mirror:
                options.reverse()
            for rule in ("linked", "fixed"):
                for action in ("keep", "move"):
                    rows.append(dict(
                        id=str(len(rows)), group=f"{pair}-{style}", family=f"train-{style}",
                        original="09:00", options=options, rule=rule, action=action,
                        field="review", split="train", benchmark="schedule",
                        gold="AB"[options.index("09:00")], prompt=f"Question {len(rows)}",
                    ))
    return rows + [dict(rows[0], id="val", split="validation")]


class RobustAuditTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.results = self.root / "results"
        self.lock = self.root / "report" / "frozen.json"
        self.data = self.root / "data"
        self.data.mkdir()
        inputs = {}
        self.enterContext(patch.multiple(audit, TRAIN=32, VALIDATION=1, HELDOUT=2, INPUTS=inputs))
        dev, mirror = examples(False), examples(True)
        test = [dict(dev[i], split="test", id=f"test-{i}") for i in range(2)]
        for name, rows in (("development", dev), ("mirrored", mirror), ("heldout", test)):
            path = self.data / (name + ".jsonl")
            write(path, rows)
            inputs[name] = audit._sha(path)
        self.outputs("teacher", 42)
        for seed in audit.SEEDS:
            for method in audit.METHODS:
                self.outputs(method, seed)

    def outputs(self, method, seed, final=False):
        teacher = method == "teacher"
        model, rev = audit.TEACHER if teacher else audit.STUDENT
        source = "development" if method == "plain" else "mirrored"
        digest, train, evaluation = audit._dataset(self.data, "heldout" if final else source)
        trained = self.results / str(seed) / method
        folder = self.results / "teacher" if teacher else trained
        if final:
            folder = self.results / "final" / "suite" / f"{method}_{seed}"
        folder.mkdir(parents=True)
        cfg = dict(method=method, seed=seed, lr=.01, weight=.1, epochs=1, quartets=4,
                   layer=21, eval_batch=48, adapter="adapter" if final else None)
        meta = dict(config=cfg, hash=digest, completed=True, model=model, revision=rev,
                    train_rows=len(train), eval_rows=len(evaluation))
        if teacher:
            # Paired means .25 and .75 imply population SD .25.
            write(folder / "signals.jsonl", [
                dict(group=r["group"], field=r["field"], linked=.3, fixed=.1, delta=.2,
                     relative=(0, .5, .5, 1)[i % 4])
                for i, r in enumerate(train[::4])
            ])
            evaluation = train + evaluation
        elif final:
            meta["adapter_sha256"] = audit._sha(trained / "adapter" / "adapter_model.safetensors")
        else:
            (folder / "adapter").mkdir()
            weights = folder / "adapter" / "adapter_model.safetensors"
            weights.write_bytes(f"{method}{seed}".encode())
            if method == "permuted":
                (folder / "permutation.json").write_text("[1,0,3,2]", encoding="utf8")
            kd = .1 if method in ("bridge", "permuted") else 0
            js = 0 if method in ("plain", "mirror") else .02
            ce = .6 if method == "plain" else .5
            auxiliary = 10 * js + kd
            meta.update(steps=2, skipped=0, normalizer=.25 if kd else 1)
            write(folder / "steps.jsonl", [
                dict(step=i + 1, epoch=1, ids=list(range(i * 16, i * 16 + 16)), skipped=False,
                     loss=ce + .1 * auxiliary, ce=ce, mean_ce=ce, auxiliary=auxiliary,
                     aligned_js=js, relative_loss=kd, lr=.01, gradient_norm=.3, elapsed_s=i + 1)
                for i in range(2)
            ])
        write(folder / "predictions.jsonl", [
            dict(r, method=method, seed=seed, pred="A", p_a=.5, logits=[0, 0]) for r in evaluation
        ])
        (folder / "manifest.json").write_text(json.dumps(meta), encoding="utf8")

    def freeze_and_score(self):
        self.assertEqual(audit.verify(self.root), {"models": 15, "predictions": 48})
        for seed in audit.SEEDS:
            for method in audit.METHODS:
                self.outputs(method, seed, final=True)
        self.assertEqual(audit.verify(self.root, final=True)["predictions"], 78)

    def test_freeze_and_verify_without_rewriting_lock(self):
        with self.assertRaisesRegex(ValueError, "Missing pre-evaluation"):
            audit.verify(self.root, final=True)
        self.freeze_and_score()
        frozen = self.lock.read_bytes()
        with self.assertRaisesRegex(ValueError, "after evaluation"):
            audit.verify(self.root)
        (self.results / "17/plain/adapter/adapter_model.safetensors").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "inventory changed"):
            audit.verify(self.root, final=True)
        self.assertEqual(self.lock.read_bytes(), frozen)

    def test_final_requires_original_adapter_and_no_steps(self):
        self.freeze_and_score()
        folder = self.results / "final/suite/mirror_17"
        manifest = folder / "manifest.json"
        meta = audit._load(manifest)
        for change in (dict(adapter_sha256="wrong"), dict(steps=1), dict(train_rows=1)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                manifest.write_text(json.dumps(dict(meta, **change)), encoding="utf8")
                audit.verify(self.root, final=True)
        manifest.write_text(json.dumps(meta), encoding="utf8")
        path = folder / "predictions.jsonl"
        rows = audit._read(path)
        for change in (dict(id=rows[1]["id"]), dict(prompt="altered"), dict(p_a=.7)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                write(path, [dict(rows[0], **change), rows[1]])
                audit.verify(self.root, final=True)

    def test_incomplete_or_mixed_inputs_prevent_freeze(self):
        path = self.results / "17/plain/manifest.json"
        correct = audit._load(path)
        wrong = audit._load(self.results / "17/mirror/manifest.json")
        for change in (dict(hash=wrong["hash"]), dict(skipped=1), dict(completed=False)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                path.write_text(json.dumps(dict(correct, **change)), encoding="utf8")
                audit.verify(self.root)
        path.unlink()
        with self.assertRaises(ValueError):
            audit.verify(self.root)
        self.assertFalse(self.lock.exists())

    def test_training_checks_whole_pairs_order_and_components(self):
        path = self.results / "17/bridge/steps.jsonl"
        first, second = audit._read(path)
        for change in (dict(ids=[*range(4, 8), *range(4), *range(8, 16)]),
                       dict(ids=[*range(8, 16), *range(8)]), dict(relative_loss=0),
                       dict(ce=.4, mean_ce=.4, loss=.43), dict(skipped=True)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                write(path, [dict(first, **change), second])
                audit.verify(self.root)

    def test_permutation_must_be_complete_and_stay_in_stratum(self):
        path = self.results / "17/permuted/permutation.json"
        rows = examples(True)[:32]
        for permutation in ([0, 1, 3, 2], [1, 0, 1, 2], [True, 0, 3, 2], [1, 0]):
            with self.subTest(permutation=permutation), self.assertRaises(ValueError):
                path.write_text(json.dumps(permutation), encoding="utf8")
                audit._permutation(path, rows)
        path.write_text("[1,0,3,2]", encoding="utf8")
        for index, change in ((0, dict(field="room")), (4, dict(family="train-3")),
                              (0, dict(options=["10:00", "09:00"]))):
            with self.subTest(change=change), self.assertRaises(ValueError):
                broken = rows.copy()
                broken[index] = dict(rows[index], **change)
                audit._permutation(path, broken)

    def test_signals_and_teacher_scale(self):
        path = self.results / "teacher/signals.jsonl"
        rows = audit._read(path)
        for bad in (rows[:-1], rows + rows[:1], [dict(rows[0], delta=.4)] + rows[1:],
                    [dict(r, relative=.1) for r in rows]):
            with self.assertRaises(ValueError):
                write(path, bad)
                audit.verify(self.root)

    def test_pinned_input_bytes(self):
        (self.data / "mirrored.jsonl").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Input bytes"):
            audit.verify(self.root)
