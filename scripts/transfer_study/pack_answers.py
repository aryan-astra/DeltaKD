"""Check all margins against pre-grade digests and split large transport archives."""
import json
from pathlib import Path
import sys
from evidence import pack
from restore_study import fingerprint


def main():
    study = json.loads(Path("out/answers/linear.json").read_text())
    assert len(study["files"]) == 43
    assert all(fingerprint(p) == h for p, h in study["files"].items())
    low = sorted(Path("out/answers/low").glob("*.npz"))
    assert len(low) == 24
    for i in range(0, len(low), 4):
        pack("low_answers_" + str(1+i//4), low[i:i+4])
    pack("full_answers", [*Path("out/answers/full").glob("*.npz"),
                          "score_study.py", "out/answers/linear.json"])


if __name__ == "__main__":
    main()
