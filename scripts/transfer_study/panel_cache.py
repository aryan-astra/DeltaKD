"""Capture panel activations in input order, with an independent reversal diagnostic."""
from pathlib import Path
import sys
import json

import numpy as np
import torch

from capture import load_model
from cohort_study import prompts
from components import BASE, read
from items import encode, save
from restore_study import fingerprint
import prefix


def main(keys):
    torch.set_num_threads(2)
    panel = read(BASE / "panel.json")
    source = BASE / "cases.json"
    assert fingerprint(source) == panel["files"][str(source)]
    net, tok = load_model("student")
    prefix.ROOT = Path("out")
    rows = read(source)
    for k in keys:
        assert k in ("panel", "inverted")
        inp = prefix.ROOT / (k + ".json")
        enc = []
        for r in rows:
            a, b = r["a"], r["b"]
            if k == "inverted":
                a, b = b, a
            enc.append(dict(domain="qqp" if r["domain"] == "mqp" else r["domain"], a=a, b=b))
        if inp.exists():
            assert read(inp) == enc
        else:
            save(inp, enc)
        # Verify question vs sentence format on all sources, including MQP.
        for g in sorted({r["domain"] for r in rows}):
            i = next(j for j, r in enumerate(rows) if r["domain"] == g)
            assert prefix.ids(tok, enc[i]) == encode(tok, prompts(rows[i], k == "inverted")[0])
        dest = prefix.ROOT / f"{k}_student.npz"
        audit = prefix.ROOT / f"{k}_prefix.json"
        if not audit.exists():
            prefix.cache(net, tok, k)
            save(audit, dict(panel=fingerprint(source), sha256=fingerprint(k + ".npy"),
                             student=fingerprint(dest), reversed=(k == "inverted")))
        assert read(audit)["student"] == fingerprint(dest)
        assert read(audit)["sha256"] == fingerprint(k + ".npy")
        assert read(audit)["panel"] == fingerprint(source)
        with np.load(dest) as f:
            assert f["states"].shape == (len(rows), 4, 1024)
            assert f["lengths"].max() <= 160
        print("Verified", k, read(audit), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
