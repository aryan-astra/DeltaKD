"""Export compact choice readouts and verify first-draw reconstruction on held features."""
import gc
import json
from pathlib import Path
import sys
import zipfile

import numpy as np

from choice.data import ROOT, DATASETS
from choice.seal import LOCK
from components import read
from restore_study import fingerprint


def build(g, k, depth):
    base = Path("answers")
    taps = [0,1] if depth==20 else [0,1,2,3]
    with np.load(ROOT/"cache"/"student_letters.npz") as f:
        word = f["w"][:k].astype("d")
    centered = word-word.mean(0)
    with np.load(ROOT/"cache"/f"student_{g}_validation.npz") as f:
        vals = f["h"][:,0,:len(taps)].astype("d").reshape(len(f["h"]),-1)
    tags, matrix, const, report = [], [], [], {}
    def check(name,w,b,target):
        score = vals @ w.T + b
        assert score.shape==target.shape
        dx = float(np.max(np.abs(score-target)))
        switches = int((score.argmax(1)!=target.argmax(1)).sum())
        assert dx<(1e-4 if name in ("raw","centered") else 1e-8)
        tags.append(name)
        matrix.append(w)
        const.append(b)
        report[name] = dict(max_error=dx, changed=switches, n=len(target))
    if depth==28:
        with np.load(ROOT/"scores"/f"{g}_student.npz") as f:
            w = np.zeros((k,len(taps)*1024))
            w[:,-1024:] = word
            check("raw",w,np.zeros(k),f["raw"])
            w = np.zeros_like(w)
            w[:,-1024:] = centered
            mu = f["mean"][0]
            check("centered",w,-mu+mu.mean(),f["centered"])
    with np.load(ROOT/"weights"/f"{g}_{depth}.npz") as f:
        center = np.concatenate([f[f"center{j}"][0] for j in taps])
        assert np.array_equal(f["draw_order"][0],np.random.default_rng(61002).permutation(768))
        for arm in ("aligned","matched","gold"):
            # Column 32 is the first fit in the 64-label block, always fixed in advance.
            coeff = f[arm][:,32].reshape(len(taps),1024)
            w = np.column_stack([a*centered/f[f"scale{i}"] for i,a in enumerate(coeff)])
            b = -(w*center).sum(1)
            with np.load(ROOT/"scores"/f"{g}_{depth}_{arm}.npz") as scores:
                check(arm,w,b,scores["original"][1,0])
    p = base/f"{g}_{depth}.npz"
    np.savez(p, w=np.stack(matrix), b=np.stack(const), names=tags)
    print(p, max(d["max_error"] for d in report.values()), sum(d["changed"] for d in report.values()))
    return dict(sha256=fingerprint(p), parity=report)


def main():
    assert fingerprint(LOCK)==read(ROOT/"summary"/"audit.json")["pinned"]
    assert all(fingerprint(p)==h for p,h in read(LOCK).items())
    dest = Path("answers")
    meta = {f"{g}_{d}":build(g,k,d) for g,(_,_,k) in DATASETS.items() for d in (20,28)}
    (dest/"proof.json").write_text(json.dumps(meta,sort_keys=True,indent=2))
    package = Path("ChoiceCheck.zip")
    with zipfile.ZipFile(package,"w",zipfile.ZIP_DEFLATED) as z:
        for p in [*sorted(dest.glob("*.npz")),dest/"choices.py",dest/"proof.json"]:
            z.write(p,p.name)
        z.write("CHOICE_DEMO.md","README.md")
        z.write("package/versions.txt","versions.txt")
    with zipfile.ZipFile(package) as z:
        assert z.testzip() is None and len(z.namelist())==10
    print(package,fingerprint(package))


def trial():
    import torch
    from answers.choices import Choices
    from choice.data import prompt
    from items import encode
    torch.set_num_threads(1)
    for depth in (20,28):
        model = Choices(depth,offline=True)
        for g,(_,_,k) in DATASETS.items():
            item = read(ROOT/f"{g}_train.json")[12]
            q, options = item["question"],item["options"]
            assert model.encode(q,options)==encode(model.tok,prompt(item,0))
            out = model.answer(q,options)
            assert len(out)==(3 if depth==20 else 5) and set(out.values())<=set(options)
            print("OK", depth,g,list(out))
        del model
        gc.collect()
        torch.cuda.empty_cache()


if __name__=="__main__":
    {"bundle": main, "trial": trial}[sys.argv[1]]()
