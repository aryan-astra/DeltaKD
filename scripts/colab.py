"""Run an experiment on an existing Colab session and verify the returned files."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import zipfile


ROOT = Path(__file__).resolve().parents[1]
TRANSPORT = ROOT / "artifacts" / "transport"
RESULTS = ROOT / "artifacts" / "results"
TELEMETRY = ROOT / "artifacts" / "office" / "telemetry.jsonl"
SOURCE = ROOT / "deltakd" / "experiment.py"
NAME = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}")
DEVICE = re.compile(r"CON|PRN|AUX|NUL|COM[0-9]|LPT[0-9]", re.I)
SENSITIVE = re.compile(
    r"https?://|hf_[a-zA-Z0-9]{12,}|ya29\.|authorization|bearer |api[-_]key|"
    r"access[-_]token|refresh[-_]token|id[-_]token|cookie:|password|secret|[?&]code=",
    re.I,
)


def stream_execution(command, timeout, log):
    """Forward progress while keeping authentication material out of run logs."""
    marker = ""
    started = False
    with subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace",
    ) as proc:
        timer = threading.Timer(timeout + 100, proc.kill)
        timer.start()
        try:
            for line in proc.stdout:
                line = re.sub(r"\x1b\[[0-9;]*[a-zA-Z]", "", line).rstrip()
                if SENSITIVE.search(line):
                    line = "[redacted]"
                if "DKMETRIC " in line:
                    started = True
                    payload = line.split("DKMETRIC ", 1)[1].lstrip()
                    try:
                        event, _ = json.JSONDecoder().raw_decode(payload)
                    except json.JSONDecodeError:
                        pass
                    else:
                        if isinstance(event, dict):
                            TELEMETRY.parent.mkdir(parents=True, exist_ok=True)
                            with TELEMETRY.open("a", encoding="utf-8") as stream:
                                print(json.dumps(event), file=stream, flush=True)
                print(line, flush=True)
                print(line, file=log, flush=True)
                if "RuntimeError: Connection was lost." in line:
                    # Some Windows clients hang on exit when their websocket closes.
                    # Stop this child only. Never replay an experiment with any progress.
                    if proc.poll() is None:
                        proc.kill()
                    proc.wait()
                    if not started and not marker:
                        raise ConnectionError("CLI lost its connection before the first metric")
                    raise RuntimeError("Connection lost after progress. Check --fetch-only.")
                if "DELTAKD_DONE " in line:
                    marker = line
            return proc.wait(), marker
        finally:
            timer.cancel()
            if proc.poll() is None:
                proc.kill()


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


# Run in an isolated namespace so one notebook kernel can serve multiple experiments.
REMOTE = r"""
from pathlib import Path
import hashlib, json, os, runpy, shutil, sys

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

base = Path("/content")
code = base / (job["id"] + ".py")
data = base / (job["id"] + ".jsonl")
output = base / "deltakd" / "runs" / job["name"]
archive = base / (job["id"] + ".zip")
if digest(code) != job["source_sha256"] or digest(data) != job["data_sha256"]:
    raise RuntimeError("Input SHA-256 mismatch")
if output.exists() or archive.exists():
    raise FileExistsError("Remote output already exists. Choose another name.")

previous = sys.argv, Path.cwd()
try:
    os.chdir(base)
    cache = "probe-cache" if job.get("probe") else "cache"
    sys.argv = [str(code), "--data", str(data), "--output", str(output),
                "--cache", str(base / "deltakd" / cache), "--session", job["session"], *job["args"]]
    if job.get("format_probe"):
        output.mkdir(parents=True)
        sys.argv = [str(code), "--data", str(data), "--output", str(output / "format.jsonl")]
    if job.get("readout"):
        sys.argv = [str(code), "--data", str(data), "--output", str(output), *job["args"]]
    try:
        runpy.run_path(str(code), run_name="__main__")
    except SystemExit as exc:
        if exc.code not in (None, 0):
            raise
finally:
    sys.argv, cwd = previous
    os.chdir(cwd)

if not output.is_dir() or not any(p.is_file() for p in output.rglob("*")):
    raise RuntimeError("Experiment did not produce files")
if output.is_symlink() or any(p.is_symlink() for p in output.rglob("*")):
    raise RuntimeError("Refusing to archive symbolic links")
with (output / "colab_run.json").open("x", encoding="utf-8") as f:
    json.dump(job, f, indent=2)
shutil.make_archive(str(archive.with_suffix("")), "zip", root_dir=output)
receipt = "DELTAKD_DONE " + job["id"] + " " + digest(archive)
archive.with_suffix(".done").write_text(receipt, encoding="ascii")
print(receipt, flush=True)
"""


def unpack(archive, target, job):
    """Extract regular files into a new directory before publishing a complete run."""
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp, zipfile.ZipFile(archive) as z:
        staging = Path(tmp) / "run"
        staging.mkdir()
        for item in z.infolist():
            parts = item.filename.removesuffix("/").split("/")
            if any(
                not re.fullmatch(r"[A-Za-z0-9_. -]+", part)
                or part.endswith((".", " "))
                or DEVICE.fullmatch(part.split(".")[0].rstrip())
                for part in parts
            ):
                raise ValueError("Unsafe archive path")
            if item.is_dir():
                continue
            path = staging.joinpath(*parts)
            path.parent.mkdir(parents=True, exist_ok=True)
            with z.open(item) as src, path.open("xb") as dst:
                shutil.copyfileobj(src, dst)
        if json.loads((staging / "colab_run.json").read_text(encoding="utf-8")) != job:
            raise ValueError("Wrong run metadata in archive")
        if os.path.lexists(target):
            raise FileExistsError("Local destination already exists")
        staging.rename(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--session", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--timeout", type=int, default=1700)
    parser.add_argument("--fetch-only", action="store_true")
    study = parser.add_mutually_exclusive_group()
    study.add_argument("--policy", action="store_true", help="Isolate the fresh rule study")
    study.add_argument("--readout", action="store_true", help="Fit or score frozen-feature heads")
    study.add_argument("--format-probe", action="store_true",
                       help="Run the standalone validation-only choice format probe")
    study.add_argument("--schema", action="store_true",
                       help="Isolate the dialogue schema diagnostic")
    study.add_argument("--probe", action="store_true",
                       help="Isolate diagnostic model and teacher passes, including remote cache")
    study.add_argument("--transfer", action="store_true",
                       help="Keep the external contrast benchmark in its own tree")
    study.add_argument("--robust", action="store_true",
                       help="Isolate the six-style robustness study from previous runs")
    study.add_argument("--paired", action="store_true",
                        help="Isolate the paired wording follow-up from the original study")
    parser.add_argument("args", nargs=argparse.REMAINDER)
    opt = parser.parse_args()
    if opt.timeout < 1:
        parser.error("--timeout must be positive")
    for name in (opt.session, opt.name):
        if not NAME.fullmatch(name) or DEVICE.fullmatch(name):
            parser.error("Use portable session and run names with letters, digits, _ or -")
    if opt.fetch_only:
        if opt.data or opt.args:
            parser.error("--fetch-only takes only --name and --session")
    elif opt.format_probe:
        if not opt.data or opt.args:
            parser.error("The format probe requires --data FILE and no extra arguments")
    elif not opt.data or opt.args[:1] != ["--"] or len(opt.args) < 2:
        parser.error("Provide --data FILE -- EXPERIMENT_ARGS")
    args = opt.args[1:]
    for arg in args:
        key = arg.split("=", 1)[0]
        if key.startswith("--") and (
            any(flag.startswith(key) for flag in ("--data", "--output", "--cache"))
            or re.search(r"password|secret|api[-_]key|^--(?:hf[-_])?token$", key, re.I)
        ):
            parser.error("Reserved path or credential argument")

    source = ROOT / "scripts" / "option_probe.py" if opt.format_probe else SOURCE
    if opt.readout:
        if not opt.fetch_only and args not in (["fit"], ["score"]):
            parser.error("Readout takes one stage, fit or score")
        source = ROOT / "scripts" / "readout.py"
    folder_name = next((key for key in ("paired", "robust", "transfer", "probe", "format_probe", "schema")
                        if getattr(opt, key)), None)
    if opt.policy or opt.readout:
        folder_name = "policy"
    folder = ROOT / "artifacts" / (folder_name or "")
    results = folder / "results" if folder_name else RESULTS
    transport = folder / "transport" if folder_name else TRANSPORT
    target = results / opt.name
    if os.path.lexists(target):
        parser.error("Local results already exist. Choose a different --name.")
    results.mkdir(parents=True, exist_ok=True)
    transport.mkdir(parents=True, exist_ok=True)
    manifest = transport / f"{opt.name}.json"
    if opt.fetch_only:
        job = json.loads(manifest.read_text(encoding="utf-8"))
        if (job["session"], job["name"]) != (opt.session, opt.name) or not re.fullmatch(
            r"deltakd_[a-f0-9]{24}", job["id"]
        ):
            parser.error("Receipt does not match the requested session and run")
    else:
        job = {
            "session": opt.session,
            "name": opt.name,
            "id": "deltakd_" + secrets.token_hex(12),
            "source_sha256": digest(source),
            "data_sha256": digest(opt.data),
            "args": args,
        }
        if opt.probe:
            job["probe"] = True
        if opt.readout:
            job["readout"] = True
        if opt.format_probe:
            job["format_probe"] = True
        with manifest.open("x", encoding="utf-8") as f:
            json.dump(job, f, indent=2)
    uid = job["id"]
    log = transport / f"{uid}.log"

    def call(action, *params):
        print(f"{uid} {action}", flush=True)
        command = ["colab", action, "-s", opt.session, *params]
        marker = ""
        with log.open("a", encoding="utf-8") as f:
            if action == "exec":
                for attempt in range(3):
                    try:
                        status, marker = stream_execution(command, opt.timeout, f)
                        break
                    except ConnectionError:
                        if attempt == 2:
                            raise
                        print("Reconnecting before first heartbeat", file=f, flush=True)
                        time.sleep(3 * (attempt + 1))
            else:
                status = subprocess.run(
                    command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=1800
                ).returncode
            print(action, status, file=f)
        if status:
            raise RuntimeError(f"colab {action} failed with exit code {status}")
        return marker

    with tempfile.TemporaryDirectory(dir=transport) as tmp:
        temp = Path(tmp)
        if opt.fetch_only:
            call("download", "/content/" + uid + ".done", temp / "receipt")
            output = (temp / "receipt").read_text(encoding="ascii")
        else:
            # The CLI file API is rooted at / while the notebook starts in /content.
            call("upload", source, "/content/" + uid + ".py")
            call("upload", opt.data.resolve(), "/content/" + uid + ".jsonl")
            entry = temp / "entry.py"
            entry.write_text(f"exec({REMOTE!r}, {{'job': {job!r}}})\n", encoding="utf-8")
            output = call("exec", "-f", entry, "--timeout", str(opt.timeout))
        match = re.search(rf"DELTAKD_DONE {uid} ([a-f0-9]{{64}})\b", output)
        if not match:
            raise RuntimeError("No valid remote completion marker")
        with log.open("a", encoding="utf-8") as f:
            print(match[0], file=f)
        archive = transport / f"{uid}.zip"
        if not archive.exists():
            incoming = temp / "download.zip"
            call("download", "/content/" + archive.name, incoming)
            if digest(incoming) != match[1]:
                raise ValueError("Downloaded archive SHA-256 mismatch")
            incoming.rename(archive)
        elif digest(archive) != match[1]:
            raise ValueError("Existing archive SHA-256 mismatch")
        unpack(archive, target, job)
    print(f"Verified {target} SHA-256 {match[1]}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, zipfile.BadZipFile, subprocess.TimeoutExpired) as e:
        sys.exit(f"Run failed: {e}")
