"""Stage the original 15 student adapters for a separate inference-only session."""
import hashlib
import json
import zipfile
from pathlib import Path


def prepare(folder=Path("artifacts/robust")):
    models = json.loads((folder / "report/frozen.json").read_text())["models"]
    payloads = {}
    for seed in (17, 42, 73):
        for method in ("plain", "mirror", "consistency", "bridge", "permuted"):
            run = f"plain/plain_{seed}" if method == "plain" else f"fit{seed}/{method}"
            source = folder / "results" / run
            record = models[f"{seed}/{method}"]
            manifest = json.loads((source / "manifest.json").read_text())
            config = manifest["config"]
            if (not manifest["completed"] or manifest["model"] != record["model"]
                    or manifest["revision"] != record["revision"]
                    or (config["method"], config["seed"]) != (method, seed)):
                raise ValueError(run)
            for suffix in ("manifest.json", "adapter/adapter_model.safetensors",
                           "adapter/adapter_config.json"):
                data = (source / suffix).read_bytes()
                if suffix.endswith("safetensors") and (
                        hashlib.sha256(data).hexdigest() != record["adapter_sha256"]):
                    raise ValueError(f"Changed adapter at {run}")
                payloads[f"{run}/{suffix}"] = data
    if len(models) != 15:
        raise ValueError("Unexpected frozen inventory")
    target = folder / "resume"
    target.mkdir(exist_ok=True)
    archive = target / "students.zip"
    with zipfile.ZipFile(archive, "w") as z:
        for key, data in sorted(payloads.items()):
            z.writestr(zipfile.ZipInfo(key), data, compress_type=zipfile.ZIP_DEFLATED)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    script = "expected = " + repr(digest) + "\nfiles = " + repr(sorted(payloads)) + "\n" + REMOTE
    (target / "restore.py").write_text(script, encoding="utf8")
    print("Verified 15 checkpoints", digest)


REMOTE = """
from pathlib import Path
import hashlib, zipfile
archive = Path("/content/dk_students.zip")
if hashlib.sha256(archive.read_bytes()).hexdigest() != expected:
    raise ValueError("Unverified archive")
with zipfile.ZipFile(archive) as z:
    for name in files:
        data = z.read(name)
        path = Path("/content/deltakd/runs") / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            with path.open("xb") as out:
                out.write(data)
        if path.read_bytes() != data:
            raise ValueError("Adapter restore mismatch")
print("VERIFIED_STUDENTS", len(files)//3, expected)
"""

if __name__ == "__main__":
    prepare()
