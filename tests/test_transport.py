"""Offline regression tests for Colab transport failures observed during the pilot."""
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from scripts import colab


class TransportTests(unittest.TestCase):
    def test_format_probe_uploads_only_the_standalone_script(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            data = root / "input.jsonl"
            data.write_text("{}\n")
            script = root / "scripts/option_probe.py"
            script.parent.mkdir()
            script.write_text("# stand-in")
            argv = ["colab.py", "--format-probe", "--session", "test", "--name", "format",
                    "--data", str(data)]
            with (patch.object(colab, "ROOT", root), patch("sys.argv", argv),
                  patch("sys.stdout", io.StringIO()),
                  patch.object(colab.subprocess, "run", side_effect=OSError("offline")) as run):
                with self.assertRaisesRegex(OSError, "offline"):
                    colab.main()
            manifest = root / "artifacts/format_probe/transport/format.json"
            job = json.loads(manifest.read_text())
            self.assertIn(script, run.call_args.args[0])
            self.assertTrue(job["format_probe"])
            self.assertEqual(job["args"], [])
            self.assertEqual(job["source_sha256"], colab.digest(script))

    def test_probe_records_isolated_cache_before_upload(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            data = root / "input.jsonl"
            data.write_text("{}\n")
            argv = ["colab.py", "--probe", "--session", "test", "--name", "swapped",
                    "--data", str(data), "--", "--method", "teacher"]
            with (patch.object(colab, "ROOT", root), patch("sys.argv", argv),
                  patch("sys.stdout", io.StringIO()),
                  patch.object(colab.subprocess, "run", side_effect=OSError("offline"))):
                with self.assertRaisesRegex(OSError, "offline"):
                    colab.main()
            job = json.loads((root / "artifacts/probe/transport/swapped.json").read_text())
            self.assertTrue(job["probe"])
            self.assertEqual(job["args"], ["--method", "teacher"])
            self.assertFalse((root / "artifacts/robust").exists())

    def test_before_heartbeat_is_retryable(self):
        with patch.object(colab.subprocess, "Popen") as popen, patch("sys.stdout", io.StringIO()):
            proc = popen.return_value.__enter__.return_value
            proc.stdout = ["RuntimeError: Connection was lost.\n"]
            with self.assertRaises(ConnectionError):
                colab.stream_execution(["colab"], 2, io.StringIO())
            proc.wait.assert_called_once()

    def test_after_heartbeat_never_replay(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "heartbeat.jsonl"
            log = io.StringIO()
            with (patch.object(colab.subprocess, "Popen") as popen,
                  patch.object(colab, "TELEMETRY", path), patch("sys.stdout", io.StringIO())):
                proc = popen.return_value.__enter__.return_value
                proc.stdout = ['DKMETRIC {"step": 1}\n', "Bearer OMITME\n",
                               "RuntimeError: Connection was lost.\n"]
                with self.assertRaisesRegex(RuntimeError, "after progress"):
                    colab.stream_execution(["colab"], 2, log)
            self.assertNotIn("OMITME", log.getvalue())
            self.assertEqual(json.loads(path.read_text()), {"step": 1})

    def test_reject_traversal_and_mismatched_receipts(self):
        with tempfile.TemporaryDirectory() as d:
            archive, out = Path(d) / "run.zip", Path(d) / "run"
            for bad in ("../x", "/absolute", "data\\x", "CON.txt", "a/../b", "not-the-run"):
                with zipfile.ZipFile(archive, "w") as z:
                    z.writestr("colab_run.json", '{"id":"other"}')
                    z.writestr(bad, "bad")
                with self.assertRaises(ValueError):
                    colab.unpack(archive, out, {"id": "expected"})
                self.assertFalse(out.exists())
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("colab_run.json", '{"id":"expected"}')
                z.writestr("adapter/weights.txt", "test")
            colab.unpack(archive, out, {"id": "expected"})
            self.assertEqual((out / "adapter/weights.txt").read_text(), "test")
            with self.assertRaises(FileExistsError):
                colab.unpack(archive, out, {"id": "expected"})
