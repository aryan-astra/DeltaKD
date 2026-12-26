"""Non-duplicating checkpoints for large caches. These remain private to the study."""
from pathlib import Path
import sys
from evidence import pack
from restore_study import fingerprint
import json


def bundle(part):
    if part in ("panel", "inverted"):
        files = [f"out/{part}_student.npz", f"out/{part}_student.json", f"out/{part}_prefix.json"]
        audit = json.loads(Path(files[-1]).read_text())
        assert audit["student"] == fingerprint(files[0])
        pack("cache_" + part, files + ["panel_cache.py"])
    elif part == "fits":
        for key in ("low", "full"):
            info = json.loads(Path(f"fit/{key}.json").read_text())
            assert all(fingerprint(Path("fit", key, p)) == h for p, h in info["models"].items())
        pack("fits", [*Path("fit/low").glob("*"), *Path("fit/full").glob("*"),
                      "fit/gold_search.npz", "fit/gold_search.csv", "fit/full.json", "fit/low.json",
                      "fit/order_permutation.npy", "fit/draws.npz", "LOCK.md", "DESIGN.md"])
    elif part == "adapter_scores":
        assert len(list(Path("out/adapter").glob("*.json"))) == 21
        pack("adapter_scores", [*Path("out/adapter").glob("*"), "replay_adapters.py", "adapter5.log"])
    else:
        raise ValueError(part)


if __name__ == "__main__":
    for part in sys.argv[1:]:
        bundle(part)
