import http.client
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
import unittest
from unittest.mock import patch

from scripts import office
from tests.test_metrics import schedule


class OfficeTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.logs = self.root / "artifacts" / "office"
        self.logs.mkdir(parents=True)
        self.page = '<script>const state = /*SNAPSHOT*/null;</script>'
        (self.root / "dashboard.html").write_text(self.page, encoding="utf-8")

    def write_rows(self, path, rows):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    def test_empty_office(self):
        data = office.status(self.root)
        self.assertEqual(data["session"]["status"], "offline")
        self.assertIsNone(data["session"]["loss"])
        self.assertEqual(data["session"]["gpus"], [])
        for field in ("agents", "events", "results", "history"):
            self.assertEqual(data[field], [])

    def test_latest_valid_session_and_only_public_fields(self):
        self.write_rows(self.logs / "agents.json", [[
            dict(id="one", name="Ada", role="QA", task="Review", status="active", key="private"),
            None, dict(status="other"),
        ]])
        self.write_rows(self.logs / "events.jsonl", [
            dict(text="HF_TOKEN=private Authorization: Bearer private", details="private"),
            [], dict(output="private")
        ])
        path = self.logs / "telemetry.jsonl"
        self.write_rows(path, [
            dict(status="idle"),
            dict(status="running", step=12, loss=None, phase="study", cpu_pct=float("nan"),
                 token="private", gpus=[dict(name="T4", used_mib=432, raw="private"), None]),
            dict(status="broken"), None,
        ])
        with path.open("ab") as stream:
            stream.write(b'{"status":"running","phase":"\xc3')
        data = office.status(self.root)
        self.assertNotIn("private", json.dumps(data, allow_nan=False))
        self.assertEqual([a["name"] for a in data["agents"]], ["Ada"])
        self.assertEqual(len(data["events"]), 1)
        self.assertEqual(data["session"]["step"], 12)
        self.assertIsNone(data["session"]["loss"])
        self.assertIsNone(data["session"]["cpu_pct"])
        self.assertEqual(data["session"]["gpus"][0]["used_mib"], 432)

    def test_history_is_bounded_chronological_and_keeps_offline_samples(self):
        samples = [
            dict(status="running", step=i, loss=1 / (i + 1), name="token=private",
                 prompt="private", gpus=[dict(name="T4", key="private")])
            for i in range(161)
        ]
        self.write_rows(self.logs / "telemetry.jsonl", samples + [
            dict(status="offline", loss=None), dict(status="broken"), None,
        ])
        data = office.status(self.root)
        history = data["history"]
        self.assertEqual(len(history), 160)
        self.assertEqual([s["step"] for s in history[:-1]], list(range(2, 161)))
        self.assertEqual(history[0]["loss"], 1 / 3)
        self.assertNotIn("private", json.dumps(history, allow_nan=False))
        self.assertEqual(history[-1], data["session"])
        self.assertEqual(history[-1]["status"], "offline")
        self.assertIsNone(history[-1]["loss"])
        self.assertEqual(history[-1]["gpus"], [])
        archive = office.status(self.root, history_limit=None)["history"]
        self.assertEqual(len(archive), 162)
        self.assertEqual(archive[0]["step"], 0)
        self.assertNotIn("private", json.dumps(archive))

    def test_scores_are_grouped_and_only_complete_schedules_count(self):
        folder = self.root / "artifacts" / "results"
        rows = [dict(r, method="delta", seed=7, prompt="private")
                for r in schedule("one") + schedule("two")]
        rows[0]["pred"] = "B"
        self.write_rows(folder / "a" / "predictions.jsonl", rows[:12])
        self.write_rows(folder / "b" / "predictions.jsonl", rows[12:] + [
            dict(rows[0], method="unfinished"), dict(rows[0], method=[]),
            dict(id="x", group="g", field="choice", benchmark="copa", method="base",
                 seed=9, split="val", gold="B", pred="B"),
        ])
        self.assertEqual(office.status(self.root)["results"], [
            dict(method="base", benchmark="copa", split="val", seed=9, score=1.0, n=1),
            dict(method="delta", benchmark="schedule", split="test", seed=7, score=0.5, n=24),
        ])

    def test_score_cache_serves_reads_during_one_blocked_scan(self):
        cache = office.ScoreCache(self.root)
        started, release, returned = Event(), Event(), Event()
        reads = []

        def blocked_results(root):
            started.set()
            release.wait(timeout=10)
            return [{"score": 1.0}]

        def poll():
            reads.extend(cache.read() for _ in range(20))
            returned.set()

        with patch.object(office, "_results", side_effect=blocked_results) as scan, \
                patch.object(office, "Thread", wraps=Thread) as workers:
            reader = Thread(target=poll, daemon=True)
            reader.start()
            try:
                self.assertTrue(started.wait(timeout=3))
                self.assertTrue(returned.wait(timeout=3), "reads blocked on the scan")
                self.assertEqual(reads, [[]] * 20)
                workers.assert_called_once()
                scan.assert_called_once_with(self.root)
            finally:
                release.set()
                reader.join(timeout=3)
                self.assertTrue(cache.lock.acquire(timeout=3))
                cache.lock.release()
            self.assertEqual(cache.read(), [{"score": 1.0}])

    def test_score_cache_refreshes_after_prediction_file_changes(self):
        path = self.root / "artifacts" / "results" / "predictions.jsonl"
        row = dict(id="x", group="g", field="choice", benchmark="copa", method="base",
                   seed=9, split="val", gold="B", pred="B")
        self.write_rows(path, [row])
        cache = office.ScoreCache(self.root)

        def refresh():
            cache.read()
            self.assertTrue(cache.lock.acquire(timeout=3))
            cache.lock.release()
            return cache.read()

        with patch.object(office, "monotonic", return_value=10) as clock, \
                patch.object(office, "_results", wraps=office._results) as scan:
            self.assertEqual(refresh()[0]["score"], 1.0)
            clock.return_value += 2
            self.assertEqual(refresh()[0]["score"], 1.0)
            scan.assert_called_once()
            self.write_rows(path, [row, dict(row, id="y", pred="A")])
            clock.return_value += 2
            self.assertEqual(refresh()[0]["score"], 0.5)
            self.assertEqual(scan.call_count, 2)

    def test_export_escapes_script_terminator_and_rejects_outside_write(self):
        attack = "</script><script>alert('hello')\u2028</script>"
        self.write_rows(self.logs / "events.jsonl", [dict(text=attack)])
        self.write_rows(self.logs / "telemetry.jsonl", [dict(status="idle", phase=attack)])
        target = self.root / "artifacts" / "DeltaKD.html"
        office.export(target, self.root)
        html = target.read_text(encoding="utf-8")
        self.assertEqual(html.count("</script>"), 1)
        self.assertNotIn(office.MARKER, html)
        payload = html.split(" = ", 1)[1].removesuffix(";</script>")
        self.assertEqual(json.loads(payload)["events"][0]["text"], attack)
        self.assertEqual(json.loads(payload)["history"][0]["phase"], attack)
        with self.assertRaises(ValueError):
            office.export("artifacts/../dashboard.html", self.root)

    def test_outside_files_are_never_read(self):
        self.assertEqual(office._read(self.logs, self.root / "dashboard.html"), b"")
        self.assertEqual(office._read(self.logs, self.logs / "../../dashboard.html"), b"")

    def test_loopback_only_read_only_routes(self):
        with office.server(0, self.root) as server:
            self.assertEqual(server.server_address[0], "127.0.0.1")
            worker = Thread(target=server.serve_forever, args=(0.01,), daemon=True)
            worker.start()
            try:
                def request(method, path, headers=None):
                    conn = http.client.HTTPConnection(*server.server_address, timeout=3)
                    try:
                        conn.request(method, path, headers=headers or {})
                        response = conn.getresponse()
                        return response.status, response.read()
                    finally:
                        conn.close()

                for path in ("/", "/dashboard.html"):
                    self.assertEqual(request("GET", path), (200, self.page.encode()))
                code, payload = request("GET", "/status.json?t=1")
                self.assertEqual(code, 200)
                self.assertEqual(json.loads(payload)["session"]["status"], "offline")
                self.write_rows(self.logs / "telemetry.jsonl", [dict(status="running", step=42)])
                code, payload = request("GET", "/status.json?t=2")
                self.assertEqual(code, 200)
                self.assertEqual(json.loads(payload)["history"][0]["step"], 42)
                for path in ("/../README.md", "/%2e%2e/s", "/artifacts/office/agents.json"):
                    self.assertEqual(request("GET", path)[0], 404)
                self.assertEqual(request("GET", "/", {"Host": "not-local.invalid"})[0], 403)
                self.assertEqual(request("POST", "/status.json")[0], 501)
            finally:
                server.shutdown()
                worker.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
