"""Per-fit confusion, ordering metrics, class-balanced accuracy and external doublets."""
from pathlib import Path
import csv
from collections import defaultdict
import json
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from registry import MAIN, OTHER, paths, read, DIR, N, LOCK
from restore_study import fingerprint


def open_exam():
    # Keep the file integrity checks independent from model selection and grading.
    proof = read(LOCK)
    assert all(fingerprint(p) == v for p, v in proof["files"].items())
    assert all(fingerprint(p) == v for p, v in read("blind/panel.json")["files"].items())
    rows, keys = read("blind/cases.json"), np.array(read("blind/key.json"))
    assert len(rows) == N == len(keys) and set(keys) == {0, 1}
    assert all("y" not in r for r in rows)
    return pd.DataFrame(rows), keys.astype(bool)


def strata(rows):
    core = rows.domain.isin(MAIN)
    released = core & (rows.origin != "train")
    result = {"main": core, "public_origin": released,
              "paws_public": (rows.domain == "paws") & released, "paws_unused": core & ~released}
    for group in MAIN + OTHER:
        result[group] = rows.domain == group
    return {k: np.flatnonzero(mask) for k, mask in result.items()}


def ratio(a, b):
    return np.divide(a, b, out=np.zeros_like(a, dtype="d"), where=b != 0)


def columns(margins, y, other):
    pred = margins > 0
    tp = pred[:, y].sum(1)
    fp = pred[:, ~y].sum(1)
    fn = y.sum() - tp
    tn = (~y).sum() - fp
    sensitivity = tp / y.sum()
    specificity = tn / (~y).sum()
    ranks = rankdata(margins, method="average", axis=1)
    npos, nneg = int(y.sum()), int((~y).sum())
    auc = (ranks[:, y].sum(1)-npos*(npos+1)/2) / (npos*nneg)
    data = dict(tp=tp, tn=tn, fp=fp, fn=fn, accuracy=(tp+tn)/len(y), yes_recall=sensitivity,
                no_recall=specificity, precision=ratio(tp, tp+fp), f1=ratio(2*tp, 2*tp+fp+fn),
                balanced=(sensitivity+specificity)/2, auc=auc,
                predicted_yes=(tp+fp)/len(y))
    if other is not None:
        rev = other > 0
        data.update(swap_change=(rev != pred).mean(1), reversed_acc=(rev == y).mean(1),
                    both_correct=((pred == y) & (rev == y)).mean(1),
                    averaged_order_acc=(((margins+other) > 0) == y).mean(1))
    return data


def doublets(rows, keys, scores, name):
    pairs = rows[rows.domain == "mqp"].groupby("anchor")
    ids = np.array(list(pairs.indices.values()))
    assert ids.shape == (1512, 2)
    ids = rows.index[rows.domain == "mqp"].to_numpy()[ids]
    assert (keys[ids].sum(1) == 1).all()
    plus = scores[:, ids[keys[ids]]]
    minus = scores[:, ids[~keys[ids]]]
    out = []
    for i in range(len(scores)):
        out.append(dict(model=name, fit=i, anchors=ids.shape[0],
            rank=float(np.mean((plus[i] > minus[i])+0.5*(plus[i] == minus[i]))),
            both=float(np.mean((plus[i] > 0) & (minus[i] <= 0)))))
    return out


def summarize(table, by):
    sizes = table.groupby(by, sort=False).size().rename("fits")
    return table.drop(columns=["fit"]).groupby(by, sort=False).mean(numeric_only=True).join(sizes).reset_index()


def main():
    rows, y = open_exam()
    subsets = strata(rows)
    ledger, details, correctness, flags = [], [], {}, {}
    start = time.monotonic()
    for j, (name, values, rev) in enumerate(paths()):
        for section, ix in subsets.items():
            result = columns(values[:, ix], y[ix], None if rev is None else rev[:, ix])
            for k in range(len(values)):
                ledger.append(dict(model=name, subset=section, fit=k, n=len(ix), positives=y[ix].sum(),
                                   **{key: x[k] for key, x in result.items()}))
        details.extend(doublets(rows, y, values, name))
        correctness[name] = np.packbits((values > 0) == y[None, :], axis=1)
        flags[name] = np.packbits(values > 0, axis=1)
        if j % 20 == 0:
            print(j, name, round(time.monotonic()-start, 1), flush=True)
    assert set(correctness) == set(read(LOCK)["models"])
    for name in flags:
        assert np.isfinite(flags[name]).all()
    np.savez(DIR / "correct.npz", **correctness)
    np.savez(DIR / "positive.npz", **flags)
    fits = pd.DataFrame(ledger)
    assert ((fits.tp + fits.fn) == fits.positives).all()
    assert ((fits.fp + fits.tn) == (fits.n-fits.positives)).all()
    fits.to_csv(DIR / "per_fit.csv", index=False)
    table = summarize(fits, ["model", "subset"])
    table.to_csv(DIR / "metrics.csv", index=False)
    uniform = table[table.subset.isin(OTHER)].groupby("model").balanced.mean().rename("outside_balanced")
    main = table[table.subset == "main"].set_index("model").join(uniform)
    main.sort_values("accuracy", ascending=False).to_csv(DIR / "leaderboard.csv")
    aux = pd.DataFrame(details)
    aux.to_csv(DIR / "intent_per_fit.csv", index=False)
    summarize(aux, ["model"]).to_csv(DIR / "intent.csv", index=False)
    print("Metrics", len(fits), "individual cells,", len(main), "methods")
    print(main.loc[["low/aligned/64", "low/score/64", "low/gold/64", "low/gold28/256",
          "full/ordered25", "adapter/features/direct", "ref/teacher", "ref/large", "ref/nli"],
          ["accuracy", "yes_recall", "no_recall", "outside_balanced"]].round(5).to_string())


if __name__ == "__main__":
    main()
