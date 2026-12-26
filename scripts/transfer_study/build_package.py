"""Ship fixed, preselected single models. The reported mean across draws is separate."""
from pathlib import Path
import json
import importlib.metadata as metadata
import platform

import numpy as np

from score_study import coefficients
from student_space import BUDGETS, REPEATS, DEPTHS
from restore_study import fingerprint

HEADS = {
    "delta20": ("low", "aligned", 64), "delta20_256": ("low", "aligned", 256),
    "gold20": ("low", "gold20", 256), "large20": ("low", "large_aligned", 64),
    "ordered25": ("full", "ordered25", 1536), "ordered28": ("full", "ordered28", 1536),
}
FOLDER = Path("package")


def main():
    manifest = {}
    for name, (group, arm, budget) in HEADS.items():
        src = Path("fit") / group / (arm+".npz")
        with np.load(src, allow_pickle=False) as params:
            w, b = coefficients(params)
        i = len(REPEATS) * BUDGETS.index(budget) if group == "low" else 0
        dest = FOLDER / (name+".npz")
        depth = DEPTHS[w.shape[1]//1024 - 1]
        np.savez(dest, w=w[:, :, i], bias=b[:, i], depth=depth)
        meta = dict(source=arm, labels_per_source=budget, blocks=depth, bytes=dest.stat().st_size,
                    sha256=fingerprint(dest), training_draw=REPEATS[0] if group == "low" else None)
        print(name, meta, flush=True)
        manifest[name] = meta
    (FOLDER / "models.json").write_text(json.dumps(manifest, sort_keys=True, indent=2))
    versions = {name: metadata.version(name) for name in (
        "torch", "transformers", "numpy", "huggingface_hub", "safetensors", "accelerate",
        "scipy", "scikit-learn", "pyarrow", "matplotlib", "pandas", "tokenizers")}
    Path("fit/environment.json").write_text(json.dumps(dict(packages=versions, python=platform.python_version()),
                                                      sort_keys=True, indent=2))
    (FOLDER / "versions.txt").write_text("\n".join(f"{k}=={v}" for k, v in list(versions.items())[:6])+"\n")


if __name__ == "__main__":
    main()
