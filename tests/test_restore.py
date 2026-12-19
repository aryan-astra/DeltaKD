import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from deltakd.restore import package


class RestoreTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.enterContext(patch("deltakd.restore.PARENTS", {"trial": "42/sft"}))
        folder = self.root / "results/trial"
        (folder / "adapter").mkdir(parents=True)
        (folder / "manifest.json").write_text(json.dumps({
            "config": {"method": "sft", "seed": 42}, "completed": True, "revision": "a"
        }), encoding="utf8")
        (folder / "adapter/adapter_config.json").write_text("{}", encoding="utf8")
        (folder / "predictions.jsonl").touch()
        self.model = folder / "adapter/adapter_model.safetensors"
        self.model.write_bytes(b"weights")
        (self.root / "report").mkdir()
        (self.root / "report/frozen.json").write_text(json.dumps({"models": {
            "42/sft": {"revision": "a", "adapter_sha256": hashlib.sha256(b"weights").hexdigest()}
        }}), encoding="utf8")

    def test_only_allowlisted_files(self):
        path, names = package(self.root)
        self.assertEqual(len(names), 3)
        self.assertFalse(any("predictions" in name for name in names))
        self.assertEqual(package(self.root)[0], path)
        with zipfile.ZipFile(path, "a") as archive:
            archive.writestr("unexpected", b"extra")
        with self.assertRaisesRegex(ValueError, "archive"):
            package(self.root)

    def test_changed_weights(self):
        self.model.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Changed weights"):
            package(self.root)
