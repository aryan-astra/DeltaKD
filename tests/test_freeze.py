import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from deltakd import freeze


class FreezeTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.runs = self.root / "results"
        (self.root / "data").mkdir()
        data = {}
        for name in freeze.INPUTS:
            path = self.root / "data" / f"{name}.jsonl"
            path.write_bytes(name.encode())
            data[name] = freeze._sha(path)
        self.enterContext(patch.object(freeze, "INPUTS", data))
        self.enterContext(patch.object(freeze, "EXPECTED", {(42, "sft"), (42, "delta")}))
        self.audit = self.enterContext(patch.object(freeze, "audit", return_value={"rows": 3376}))
        self.create(False)

    def create(self, final):
        for method in ("sft", "delta"):
            folder = (self.runs / "final" if final else self.runs) / method
            folder.mkdir(parents=True)
            cfg = dict(method=method, layer=21, seed=42, eval_batch=24,
                       adapter=method if final else None)
            meta = dict(config=cfg, model="student", revision="pinned", completed=True,
                        train_rows=0 if final else 2160, eval_rows=1188 if final else 608)
            weights = self.runs / method / "adapter" / "adapter_model.safetensors"
            if final:
                meta["adapter_sha256"] = freeze._sha(weights)
                self.audit.return_value = {"rows": 5752}
            else:
                weights.parent.mkdir()
                weights.write_bytes(method.encode())
                meta.update(steps=180, skipped=0)
                (folder / "steps.jsonl").write_text('{"ids":[1,2],"ce":0.5}', encoding="utf8")
            (folder / "predictions.jsonl").touch()
            (folder / "manifest.json").write_text(json.dumps(meta), encoding="utf8")

    def test_frozen_and_local_models_must_match(self):
        freeze.verify(self.root)
        self.create(True)
        freeze.verify(self.root, final=True)
        with self.assertRaisesRegex(ValueError, "after evaluation"):
            freeze.verify(self.root)
        path = self.runs / "delta" / "adapter" / "adapter_model.safetensors"
        path.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "differ"):
            freeze.verify(self.root, final=True)

    def test_wrong_training_order(self):
        path = self.runs / "delta" / "steps.jsonl"
        path.write_text('{"ids":[2,1],"ce":0.5}', encoding="utf8")
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            freeze.verify(self.root)

    def test_changed_inputs(self):
        (self.root / "data" / "evaluation.jsonl").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Input bytes"):
            freeze.verify(self.root)
