"""Rebuild the public contract task in Colab from the pinned upstream distribution."""

import argparse
import tempfile
import subprocess
import sys
from pathlib import Path
from urllib.request import urlopen

from deltakd.contract_data import FILES, ROOT, sha

REVISION = "ecfd46f751729b53bcdff19cbdfd5e91e2526a2a"
BASE = f"https://raw.githubusercontent.com/thinking-machines-lab/tinkerbench/{REVISION}/tasks/contract-clauses"
CUAD = "https://zenodo.org/api/records/4595826/files/CUAD_v1.zip/content"
FILES_TO_GET = {
    "cuad/build_data.py": "708cdbb74997b5b0236c7725593e39c3cffb19326208d1a0fa9164ba6771b67f",
    "cuad/data.sha256": "b3cf29f904ea8cbcd9ef3fea80447571c100cef57185c3622dd489b47a56c6fa",
    "cuad/excluded_contracts.txt": "5ce421b6a6ed268ff48dfdd96faf152b1b282d4ed5b8cd133228cb110c76496b",
    "data/types.json": "20af58099ab7e4ee7d71181fe097026b24f9c1931f14fec69a696d98eb3e24ab",
    "workspace/clauses/chunk.py": "b8f8a76ef6c7cfab81434c0f8129b453ff404b5ca7758fe73c2e18ef3aae3a03",
    "workspace/clauses/items.py": "056122518690e333943b670842f3f935f19f2c0239599190453020c9260f93e6",
    "workspace/clauses/score.py": "031d5bf42ca1696f3ad2c61629443a53d19d310be2c7ed7a9f6be76a5dca1623",
}


def fetch(url, path, expected, limit):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            out_path = Path(tmp) / "download"
            with urlopen(url, timeout=150) as res, out_path.open("xb") as out:
                remaining = limit
                while data := res.read(1 << 20):
                    remaining -= len(data)
                    if remaining < 0:
                        raise ValueError("Oversize download")
                    out.write(data)
            if sha(out_path) != expected:
                raise ValueError(f"Unverified {path}")
            out_path.rename(path)
    if sha(path) != expected:
        raise ValueError(f"Unexpected bytes in {path}")


def prepare(check):
    root = ROOT / "source"
    for name, checksum in FILES_TO_GET.items():
        fetch(f"{BASE}/environment/{name}", root / name, checksum, 100_000)
    archive = ROOT / "CUAD_v1.zip"
    fetch(CUAD, archive, "88b694d99007d39777fa44cd72daf8297773d285dc3eab0091ba32078888d18e", 110_000_000)
    if not check:
        if (ROOT / "build").exists():
            raise FileExistsError("Existing build. Use --check to verify it.")
        subprocess.run([sys.executable, "-I", "-B", str(root / "cuad/build_data.py"),
                        str(archive), str(ROOT / "build")], check=True)
    for split, (filename, expected, count) in FILES.items():
        path = ROOT / "build" / filename
        if sha(path) != expected:
            raise ValueError(f"Unexpected {split} split")
        print(split, count, expected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify a completed build")
    prepare(parser.parse_args().check)
