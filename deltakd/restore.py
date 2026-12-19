"""Transfer only the six frozen pilot adapters to a fresh Colab session."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile

PARENTS = {
    "v2_sft": "42/sft", "delta42": "42/delta",
    **{f"rep{s}/{method}": f"{s}/{method}" for s in (17, 73) for method in ("sft", "delta")},
}
FILES = ("manifest.json", "adapter/adapter_config.json", "adapter/adapter_model.safetensors")


def package(root):
    models = json.loads((root / "report/frozen.json").read_text(encoding="utf8"))["models"]
    target = root / "paired" / "frozen.zip"
    target.parent.mkdir(parents=True, exist_ok=True)
    sources = {}
    for parent, key in PARENTS.items():
        directory = root / "results" / parent
        manifest = json.loads((directory / FILES[0]).read_text(encoding="utf8"))
        cfg = manifest["config"]
        actual = f"{cfg['seed']}/{cfg['method']}"
        if actual != key or not manifest["completed"] or manifest["revision"] != models[key]["revision"]:
            raise ValueError(f"Invalid parent run {parent}")
        for name in FILES:
            sources[f"{parent}/{name}"] = directory / name
        digest = hashlib.sha256((directory / FILES[-1]).read_bytes()).hexdigest()
        if digest != models[key]["adapter_sha256"]:
            raise ValueError(f"Changed weights for {parent}")
    if not target.exists():
        with zipfile.ZipFile(target, "x", zipfile.ZIP_STORED) as archive:
            for member, path in sources.items():
                archive.write(path, member)
    with zipfile.ZipFile(target) as archive:
        if sorted(archive.namelist()) != sorted(sources) or any(
                archive.read(k) != p.read_bytes() for k, p in sources.items()):
            raise ValueError("Adapter archive does not match source files")
    return target, sorted(sources)


def restore(root, session):
    archive, members = package(root)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    remote = "/content/frozen-" + digest + ".zip"
    entry = archive.with_name("restore_remote.py")
    entry.write_text(f"""import hashlib, zipfile
from pathlib import Path

source = Path({remote!r})
if hashlib.sha256(source.read_bytes()).hexdigest() != {digest!r}:
    raise ValueError("Transfer checksum mismatch")
folder = Path("/content/deltakd/runs")
with zipfile.ZipFile(source) as archive:
    for name in {members!r}:
        payload = archive.read(name)
        dest = folder / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            if dest.read_bytes() != payload:
                raise FileExistsError(dest)
        else:
            with dest.open("xb") as fp:
                fp.write(payload)
print("DELTAKD_RESTORED", {digest!r})
""", encoding="utf8")
    subprocess.run(["colab", "upload", "-s", session, str(archive), remote], check=True, timeout=300)
    result = subprocess.run(["colab", "exec", "-s", session, "-f", str(entry), "--timeout", "120"],
                            capture_output=True, encoding="utf8", errors="replace", timeout=180)
    if result.returncode or "DELTAKD_RESTORED " + digest not in result.stdout:
        raise RuntimeError("No verified restore receipt. A retry with the same archive is safe.")
    print("Verified frozen adapter transfer", digest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--session", required=True)
    restore(Path("artifacts"), p.parse_args().session)
