"""Read-only local DeltaKD dashboard. Only explicitly public fields leave this process."""

import argparse
from collections import defaultdict, deque
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import sys
from threading import Lock, Thread
from time import monotonic

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from deltakd.metrics import summarize

MARKER = "/*SNAPSHOT*/null"
_SECRET = re.compile(
    r"(?i)\b(?:(?:bearer|basic)\s+\S+"
    r"|(?:[\w-]+[_-])?(?:token|api[_-]?key|password|secret|authorization)"
    r"\s*[:=]\s*(?:(?:bearer|basic)\s+)?\S+"
    r"|(?:hf_|gh[pousr]_|github_pat_|sk-)[\w-]{8,})"
)


def _text(value):
    return _SECRET.sub("[redacted]", value) if isinstance(value, str) else None


def _number(value):
    if type(value) in (int, float) and -1e30 < value < 1e30:
        return value
    return None


def _inside(root, path):
    try:
        resolved = path.resolve()
        if resolved.is_relative_to(root):
            return resolved
    except (OSError, RuntimeError):
        pass
    return None


def _read(root, path):
    resolved = _inside(root, path)
    try:
        if resolved and resolved.is_file():
            return resolved.read_bytes()
    except OSError:
        pass
    return b""


def _parse(raw):
    try:
        return json.loads(raw)
    except (ValueError, RecursionError):
        return None


def _records(root, path):
    for line in _read(root, path).splitlines():
        row = _parse(line)
        if isinstance(row, dict):
            yield row


def _session(row):
    """Use the same public fields for the latest sample and every historical sample."""
    session = {k: _text(row.get(k)) for k in ("name", "phase", "method", "sampled_at")}
    session["status"] = row.get("status", "offline")
    for key in ("step", "total", "loss", "cpu_pct", "ram_used_gib", "ram_total_gib"):
        session[key] = _number(row.get(key))
    session["gpus"] = []
    devices = row.get("gpus")
    if isinstance(devices, list):
        for gpu in devices:
            if isinstance(gpu, dict):
                usage = {k: _number(gpu.get(k)) for k in ("util_pct", "used_mib", "total_mib")}
                session["gpus"].append({"name": _text(gpu.get("name")), **usage})
    return session


def _results(root):
    runs = defaultdict(list)
    directory = _inside(root, root / "artifacts" / "results")
    if not directory:
        return []
    for path in sorted(directory.rglob("predictions.jsonl")):
        for row in _records(root, path):
            keys = [row.get(k) for k in ("method", "benchmark", "split")]
            if not all(isinstance(k, str) and re.fullmatch(r"[\w.-]+", k) for k in keys):
                continue
            if type(row.get("seed")) is int:
                # Discard prompts, logits and other large private fields before grouping.
                metrics = ("id", "group", "field", "rule", "action", "changed",
                           "benchmark", "split", "gold", "pred")
                runs[(*keys, row["seed"])].append({k: row.get(k) for k in metrics})

    scores = []
    for (method, benchmark, split, seed), rows in sorted(runs.items()):
        try:
            stats = summarize(rows)
        except (ValueError, TypeError, KeyError):
            continue  # A producer may still be writing a group.
        scores.append(dict(method=_text(method), benchmark=benchmark, split=_text(split),
                           seed=seed, score=stats["primary"], n=stats["n"]))
    return scores


class ScoreCache:
    """Keep slow prediction scans off the live telemetry request path."""

    def __init__(self, root):
        self.root = root
        self.scores = []
        self.signature = None
        self.next_check = 0
        self.lock = Lock()

    def _signature(self):
        folder = _inside(self.root, self.root / "artifacts" / "results")
        entries = []
        if folder:
            for path in sorted(folder.rglob("predictions.jsonl")):
                resolved = _inside(self.root, path)
                if resolved:
                    stat = resolved.stat()
                    entries.append((resolved, stat.st_mtime_ns, stat.st_size, stat.st_ino))
        return tuple(entries)

    def refresh(self):
        try:
            before = self._signature()
            if self.signature != before:
                scores = _results(self.root)
                if self._signature() == before:
                    self.scores = scores
                    self.signature = before
        except OSError:
            pass  # A transfer can rename files while we scan. Retry on a later poll.
        finally:
            self.next_check = monotonic() + 1
            self.lock.release()

    def read(self):
        if monotonic() >= self.next_check and self.lock.acquire(blocking=False):
            Thread(target=self.refresh, daemon=True).start()
        return self.scores


def status(root=ROOT, *, history_limit=160, scores=None):
    office = root / "artifacts" / "office"
    roster = _parse(_read(root, office / "agents.json"))
    agents = []
    if isinstance(roster, list):
        for row in roster:
            if isinstance(row, dict) and row.get("status") in ("active", "done", "waiting"):
                keys = ("id", "name", "role", "task", "status")
                agents.append({k: _text(row.get(k)) for k in keys})
    events = [
        {"time": _text(event.get("time")), "text": _text(event["text"])}
        for event in _records(root, office / "events.jsonl")
        if isinstance(event.get("text"), str)
    ]
    samples = (r for r in _records(root, office / "telemetry.jsonl")
               if r.get("status") in ("running", "idle", "offline"))
    history = [_session(row) for row in deque(samples, maxlen=history_limit)]
    return dict(updated_at=datetime.now(timezone.utc).isoformat(), agents=agents,
                session=history[-1] if history else _session({}), history=history,
                results=_results(root) if scores is None else scores, events=events)


def export(destination, root=ROOT):
    output = (root / destination).resolve()
    if not output.is_relative_to(root / "artifacts") or output.suffix.lower() != ".html":
        raise ValueError("Choose an HTML file under artifacts/")
    template = _read(root, root / "dashboard.html").decode("utf-8")
    if template.count(MARKER) != 1:
        raise ValueError("Expected one snapshot marker in dashboard.html")
    # JSON is embedded in a script block. Escape every '<', including closing script tags.
    # Include the complete recorded timeline once, outside the polling path.
    data = json.dumps(status(root, history_limit=None), allow_nan=False, ensure_ascii=True)
    data = data.replace("<", r"\u003c")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(template.replace(MARKER, data), encoding="utf-8")


class DashboardHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        port = self.server.server_port
        host = self.headers.get("Host", "").lower()
        local = (f"127.0.0.1:{port}", f"localhost:{port}")
        if host not in local and not (port == 80 and host in ("127.0.0.1", "localhost")):
            self.send_error(403)
            return
        path = self.path.partition("?")[0]
        root = self.server.root
        if path in ("/", "/dashboard.html"):
            body = _read(root, root / "dashboard.html")
            mime = "text/html"
        elif path == "/status.json":
            body = json.dumps(status(root, scores=self.server.scores.read()),
                              allow_nan=False).encode("utf-8")
            mime = "application/json"
        else:
            body = None
        if not body:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.end_headers()
        self.wfile.write(body)


def server(port=8765, root=ROOT):
    httpd = ThreadingHTTPServer(("127.0.0.1", port), DashboardHandler)
    httpd.root = root
    httpd.scores = ScoreCache(root)
    httpd.scores.read()
    return httpd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--port", type=int, default=8765)
    mode.add_argument("--export", type=Path, metavar="artifacts/DeltaKD.html")
    args = parser.parse_args()
    if args.export:
        export(args.export)
    else:
        with server(args.port) as httpd:
            try:
                httpd.serve_forever()
            except KeyboardInterrupt:
                pass


if __name__ == "__main__":
    main()
