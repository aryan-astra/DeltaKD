"""Reconstruct the three training caches. Save hashes even on a byte mismatch."""
import json
import sys
from pathlib import Path

import torch

import prefix
from adapter import readout
from capture import load_model
from restore_study import fingerprint


def main():
    torch.set_num_threads(2)
    net, tok = load_model("student")
    root = Path("fit/base")
    root.mkdir(exist_ok=True)
    prefix.ROOT = root
    records = {}
    for split in ("train", "dev"):
        (root / (split + ".json")).write_bytes(Path(f"run/{split}.json").read_bytes())
    for key in ("train", "reverse", "dev"):
        ref = Path(f"run/{key}_student.json")
        expected = prefix.read(ref)["output"]
        dest = root / f"{key}_student.npz"
        if not dest.exists() or not dest.with_suffix(".json").exists():
            prefix.cache(net, tok, key)
        digest = fingerprint(dest)
        assert digest == prefix.read(dest.with_suffix(".json"))["output"]
        records[key] = dict(identical_archive=digest == expected, new=digest, prior=expected,
                            prefix_sha256=fingerprint(key + ".npy"))
        print(key, records[key], flush=True)
        if digest == expected and not ref.with_suffix(".npz").exists():
            ref.with_suffix(".npz").hardlink_to(dest)
    import numpy as np
    np.save("fit/lm_head.npy", readout(net).cpu().numpy())
    Path("fit/prefix_audit.json").write_text(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
