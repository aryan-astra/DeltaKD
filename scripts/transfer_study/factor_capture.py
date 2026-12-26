"""Matched complementary training prompts for a student acting as its own teacher."""
from pathlib import Path

import numpy as np
import torch

from capture import load_model
from components import read
from cohort_study import prompts
from large import ROLES, extract
from preload import REVISIONS
from restore_study import fingerprint


def main():
    torch.set_num_threads(2)
    role = "own"
    ROLES[role] = (REVISIONS["student"], [14, 20, 25, 28])
    rows = read("run/train.json")
    assert len(rows) == 4608
    if "prompts" in rows[0]:
        assert all(list(prompts(r)) == list(r["prompts"]) for r in rows)
    model, tok = load_model("student")
    extract(role, model, tok, "train", 48)
    p = Path("out/train_own.npz")
    assert fingerprint(p) == read(p.with_suffix(".json"))["sha256"]
    with np.load("out/train_large.npz") as large, np.load(p) as cur:
        assert cur["h"].shape == (4608, 2, 4, 1024)
        assert np.array_equal(large["lengths"], cur["lengths"])
        ref = cur["h"][:, :, -1, :].astype("d") @ cur["readout"].astype("d").T
        err = float(abs(ref - cur["logits"]).max())
        print("Self consistency maximum error", err)
        assert err < 0.001


if __name__ == "__main__":
    main()
