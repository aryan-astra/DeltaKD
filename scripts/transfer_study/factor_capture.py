"""Matched complementary training prompts for a student acting as its own teacher."""
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer
from extra_models import LARGE
from items import encode
from sample import queries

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
    assert all(prompts(r) == queries(r["domain"], [r["a"], r["b"]]) for r in rows)
    p = Path("out/train_own.npz")
    if not p.with_suffix(".json").exists():
        model, tok = load_model("student")
        extract(role, model, tok, "train", 48)
        del model, tok
    src = fingerprint("run/train.json")
    assert all(read(path)["source"]==src for path in [
        p.with_suffix(".json"), "run/train_teacher.json", "out/train_large.json"])
    assert read("run/train_teacher.json")["digest"]==fingerprint("run/train_teacher.npz")
    assert fingerprint(p) == read(p.with_suffix(".json"))["sha256"]
    with np.load("out/train_large.npz") as large, np.load(p) as cur:
        assert cur["h"].shape == (4608, 2, 4, 1024)
        # 2507's native generation cue omits four empty-thinking tokens.
        # Check every token prefix instead of assuming equal template lengths.
        batch = [s for row in rows for s in prompts(row)]
        def sequence(checkpoint):
            name, rev = checkpoint
            tok = AutoTokenizer.from_pretrained(name, revision=rev, local_files_only=True)
            return [encode(tok, msg) for msg in batch]
        a = sequence(REVISIONS["student"])
        b = sequence(REVISIONS["teacher"])
        c = sequence(LARGE)
        assert a == b
        assert len({tuple(r[-4:]) for r in a}) == 1
        assert all(x[:-4] == y for x, y in zip(a, c, strict=True))
        for seq, record in ((a, cur), (c, large)):
            assert np.array_equal(np.array(list(map(len, seq))).reshape(-1, 2), record["lengths"])
        print("Verified all user prompts and native template suffixes", len(a))
        ref = cur["h"][:, :, -1, :].astype("d") @ cur["readout"].astype("d").T
        err = float(abs(ref - cur["logits"]).max())
        print("Self consistency maximum error", err)
        assert err < 0.001


if __name__ == "__main__":
    main()
