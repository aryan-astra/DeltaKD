"""Validate the choice release against source rows and saved single-pass contributions."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

from choice.data import ROOT, DATASETS, clean, previous, tables
from choice.seal import LOCK
from components import key, read
from restore_study import fingerprint

SUMMARY = ROOT / "summary"


def verify_keys():
    old = previous()
    seen, contexts = set(), set()
    log = {}
    for part in ("validation", "train"):
        for group in DATASETS:
            src = tables(group, part, log)
            rows = read(ROOT/f"{group}_{part}.json")
            labels = read(ROOT/f"{group}_{part}_key.json")
            for row, k in zip(rows, labels, strict=True):
                c, q, candidates, y = src[row["id"]]
                q = (clean(c)+"\n" if c else "") + clean(q)
                assert row["question"] == q
                assert sorted(row["options"]) == sorted(map(clean, candidates))
                assert row["options"][k] == clean(candidates[y])
                assert key(q) not in old and key(q) not in seen
                seen.add(key(q))
                if c:
                    assert key(clean(c)) not in contexts
                    contexts.add(key(clean(c)))
    assert log==read(ROOT/"release.json")["raw"]
    return len(seen)


def verify_decisions():
    t = pd.read_csv(SUMMARY/"per_fit.csv").set_index(["source","model", "fit"]).sort_index()
    errors, checks = [], 0
    with np.load(SUMMARY/"predictions.npz") as pred:
        for group, (_, _, k) in DATASETS.items():
            y = np.array(read(ROOT/f"{group}_validation_key.json"))
            for token in pred.files:
                domain, model = token.split("/", 1)
                if group != domain:
                    continue
                first, rotated, average = pred[token]
                assert first.shape[1] == len(y)
                means = t.loc[(group,model)]
                for col, val in dict(accuracy=first==y, rotated=rotated==y, agreement=first==rotated,
                                    two_order=average==y, both=(first==y)&(rotated==y)).items():
                    assert np.allclose(means[col], val.mean(1), atol=1e-12)
                checks += first.size
            # From original FP16 states and letter weights, recompute a fixed selection of
            # each model's raw margins in both positions, without the training transformations.
            with np.load(ROOT/"cache"/f"student_{group}_validation.npz") as cache:
                keep = np.linspace(0,len(y)-1,32,dtype=int)
                h = cache["h"][keep].astype("d")
                raw = cache["logits"][keep]
            with np.load(ROOT/"cache"/"student_letters.npz") as f:
                words = f["w"][:k].astype("d")
                assert abs(h[:, :, 3] @ words.T - raw).max()<5e-4
                words -= words.mean(0)
            for depth, taps in ((20, (0,1)), (28,(0,1,2,3))):
                with np.load(ROOT/"weights"/f"{group}_{depth}.npz") as weights:
                    for role in ("aligned","matched","tuned_score","gold","prior",
                                 "student_features","null0","null1","null2"):
                        with np.load(ROOT/"scores"/f"{group}_{depth}_{role}.npz") as scores:
                            for view, label in enumerate(("original","rotated")):
                                feat = np.concatenate([
                                    ((h[:, view, idx] - weights[f"center{idx}"][view])[:, None, :]*words)
                                     /weights[f"scale{idx}"] for idx in taps], axis=-1)
                                new = feat.reshape(-1,feat.shape[-1]) @ weights[role][:,[0,32,64,95]]
                                manual = new.T.reshape(4,len(keep),k)
                                if view:
                                    manual = manual[:, :, [k-1, *range(k-1)]]
                                direct = scores[label].reshape(-1,len(y),k)[[0,32,64,95]][:,keep]
                                errors.append(float(np.abs(manual-direct).max()))
    assert max(errors)<1e-7
    assert checks==4009*(2*9*32*3+4)
    return checks, max(errors)


if __name__=="__main__":
    assert all(fingerprint(f)==h for f,h in read(LOCK).items())
    n = verify_keys()
    m, err = verify_decisions()
    assert n==6313
    report = dict(rows=n, first_order_decisions=m, score_maxerr=err, pinned=fingerprint(LOCK))
    (SUMMARY/"audit.json").write_text(json.dumps(report, indent=2))
    print(report)
