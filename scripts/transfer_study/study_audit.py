"""Independent integrity checks using signed decisions, archived candidates and sklearn metrics."""
import csv
import json
from collections import Counter
from pathlib import Path
from itertools import chain

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, f1_score

from components import key, exposures
from registry import MAIN, OTHER, DIR, N, LOCK, paths, read
from metrics_study import open_exam
from restore_study import fingerprint
from replicate import SEEDS, ARMS, model_dir
from contrasts_study import build


def check_rows(rows, y):
    forbidden = exposures()
    seen, texts, answer = set(), set(), {}
    for i, r in rows.iterrows():
        a, b = key(r.a), key(r.b)
        assert a!=b and a not in forbidden and b not in forbidden
        u = tuple(sorted([a, b]))
        assert u not in seen
        seen.add(u)
        if r.domain in MAIN:
            assert not ({a, b} & texts)
            texts.update([a, b])
        pair = (r.domain, r.idx, r.a, r.b, r.group)
        assert pair not in answer
        answer[pair] = int(y[i])
    assert len(seen)==N and len(texts)==24576
    for r in rows.itertuples():
        if r.domain not in MAIN:
            assert not ({key(r.a), key(r.b)} & texts)
    for tag in ("main", "outside"):
        loc = Path(tag+"_candidates.jsonl")
        assert fingerprint(loc) == read("blind/graph.json")[tag]["digest"]
        with loc.open() as f:
            for line in f:
                g, i, a, b, label, origin, group = json.loads(line)
                item = (g, i, a, b, group)
                if item in answer:
                    assert answer.pop(item)==label
    assert not answer
    for g in MAIN:
        sub = rows[rows.domain==g]
        assert sub.cluster.nunique()==len(sub)==4096 and y[sub.index].sum()==2048
    assert rows.groupby("domain").cluster.nunique().to_dict()==read("blind/panel.json")["clusters"]
    return dict(checked=N, distinct_main=len(texts), exposed=len(forbidden), history_overlap=0)


def check_scores(rows, y):
    scores = pd.read_csv(DIR/"per_fit.csv").set_index(["model","subset","fit"]).sort_index()
    metrics = pd.read_csv(DIR/"metrics.csv").set_index(["model","subset"]).sort_index()
    claims = read(LOCK)
    domain, origin = rows.domain.to_numpy(), rows.origin.to_numpy()
    is_main = np.isin(domain, MAIN)
    sets = dict(main=is_main, public_origin=is_main & (origin!="train"),
                paws_public=(domain=="paws") & (origin!="train"),
                paws_unused=is_main & (origin=="train"))
    sets.update({k: domain==k for k in (*MAIN, *OTHER)})
    checks, n = 0, 0
    comp = {}
    with np.load(DIR/"correct.npz") as truth, np.load(DIR/"positive.npz") as positive:
        for name, values, twin in paths():
            pred = values>0
            correct = pred == y
            n += len(pred)
            assert len(pred)==claims["models"][name]
            assert np.array_equal(correct, np.unpackbits(truth[name], axis=1, count=N))
            assert np.array_equal(pred, np.unpackbits(positive[name], axis=1, count=N))
            comp[name] = correct.astype("f")
            for key, sub in sets.items():
                table = scores.loc[(name,key)]
                assert table.index.tolist()==list(range(len(pred)))
                k = y[sub]
                q = pred[:, sub]
                encoded = 2*k.astype(int)+q
                for code, cell in enumerate(("tn", "fp", "fn", "tp")):
                    assert np.array_equal(table[cell], (encoded==code).sum(1))
                expected = (q==k).mean(1)
                assert np.allclose(table.accuracy, expected)
                assert np.isclose(expected.mean(), metrics.loc[(name,key),"accuracy"])
                if twin is not None:
                    assert np.allclose(table.swap_change, (q!=(twin[:, sub]>0)).mean(1))
                if key == "main":
                    for i in set([0, len(q)-1]):
                        assert np.isclose(table.auc.iloc[i], roc_auc_score(k, values[i, sub]))
                        assert np.isclose(table.f1.iloc[i], f1_score(k, q[i], zero_division=0))
                        checks += 1
    assert n==claims["total_fits"] and n*len(sets)==len(scores)
    trials = pd.read_csv(DIR/"paired.csv").set_index("comparison")
    c = build(comp)
    assert set(c)==set(trials.index)
    with np.load(DIR/"paired_draws.npz") as z:
        assert z["keys"].tolist()==list(c)
        for kind in ("fixed", "crossed"):
            assert z[kind].shape==(20000,len(c)) and np.isfinite(z[kind]).all()
            quant = np.quantile(z[kind], [.025/3, .025, .975, 1-.025/3], axis=0)
            names = [kind + k for k in ("_adj_lo", "_lo", "_hi", "_adj_hi")]
            assert np.allclose(quant.T, trials.loc[list(c), names])
    for method, (group, mat, bound) in c.items():
        r = trials.loc[method]
        assert np.isclose(r.difference, mat[:, is_main].mean()*100., atol=1e-5)
        lo = min(r.fixed_adj_lo, r.crossed_adj_lo) if group=="practical" else min(r.fixed_lo, r.crossed_lo)
        assert bool(lo>bound)==bool(r.passed)
    return dict(grading_sets=len(sets), models=len(comp), outputs=n, cells=len(scores),
                auc_f1_checks=checks, comparisons=len(c), binary_predictions=n*len(y))


def adapters():
    cells = []
    steps = []
    for seed in SEEDS:
        root = model_dir(seed)
        models = read(root / "selection.json")["models"]
        for name in ARMS:
            rows = read(root / (name+"_epochs.json"))
            assert [r["steps"] for r in rows]==[144,288]
            assert max(rows, key=lambda r:r["accuracy"])==models[name]
            table = pd.read_csv(root / (name+"_steps.csv"))
            assert len(table)==288 and sorted(table.epoch.unique())==[1,2]
            assert np.isfinite(table.select_dtypes("number")).all(axis=None)
            steps.append(table.assign(seed=seed, arm=name))
            for choice in rows:
                chk = root / Path(choice["checkpoint"]).name
                assert fingerprint(chk)==choice["digest"]
                dev = np.load(root / (name+"_"+str(choice["epoch"])+"_dev.npy"))
                y = np.array([k["y"] for k in read("run/dev.json")], dtype=bool)
                assert dev.shape==y.shape and np.mean((dev>0)==y)==choice["accuracy"]
            ref = read(f"out/adapter/{seed}_{name}.json")
            assert ref["adapter"]==models[name]
            cells.append(dict(seed=seed, arm=name, chosen=ref["adapter"]["epoch"],
                              largest_change=ref["max_replay_change"],dev_acc=ref["adapter"]["accuracy"]))
    joined = pd.concat(steps, ignore_index=True)
    joined.to_csv(DIR/"training_steps.csv", index=False)
    pd.DataFrame(cells).to_csv(DIR/"training_selection.csv", index=False)
    return dict(selections=len(cells), checked_checkpoints=len(cells)*2, steps=len(joined),
                largest_change=max(k["largest_change"] for k in cells))


def live():
    report = {}
    for name in ("delta20","ordered25"):
        info = read(f"out/live/{name}.json")
        assert fingerprint("package/delta.py")==info["code"]
        assert fingerprint(f"package/{name}.npz")==info["head"]
        with np.load(f"out/live/{name}.npz") as f:
            flips = int(np.count_nonzero((f["live"]>0) != (f["cached"]>0)))
            solo = int(np.count_nonzero((f["solo"]>0) != (f["cached"][f["subset"]]>0)))
        assert flips==info["decision_changes"] and solo==info["single_changes"]
        report[name] = dict(flips=flips, n=N, solo_flips=solo, solo_n=info["single_n"])
    return report


def supplements():
    index = read(LOCK)["files"]
    for tag in ("source_swap","unsorted"):
        assert fingerprint(f"out/{tag}/index.json")==index[f"out/{tag}/index.json"]
    for a in ("own", "teacher","large"):
        for b in ("own", "teacher","large"):
            cells = pd.read_csv(DIR/"source_cells.csv")
            cells = cells[(cells.prior==a)&(cells.hidden==b)].set_index("budget")
            if a==b and a!="own":
                df = pd.read_csv(DIR/"leaderboard.csv").set_index("model")
                key = "aligned" if a=="teacher" else "large_aligned"
                for budget in (16,64,256):
                    assert np.isclose(cells.loc[budget, "main"], 100*df.loc[f"low/{key}/{budget}", "accuracy"])
    c = pd.read_csv(DIR/"random_counts.csv")
    assert len(c)==192 and (c.positives<c["size"]).all()
    assert (c.positives!=c["size"]/2).any()
    return dict(swap=9, ordinary_sampling=11, sampling_draws=32)


if __name__ == "__main__":
    records, y = open_exam()
    audit = dict(proof=fingerprint(LOCK), panel=fingerprint("blind/panel.json"),
                 candidates=check_rows(records,y), scores=check_scores(records,y),
                 adapters=adapters(), live=live(), supplements=supplements())
    (DIR/"audit.json").write_text(json.dumps(audit, indent=2))
    print(audit)
