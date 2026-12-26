"""Construct an offline, training-only Colab lab with an independent NumPy implementation."""
import hashlib
from pathlib import Path
import json
import sys
import tempfile
import time

import nbformat as nb
import numpy as np

from confirmation.common import CACHE, CODE, DATA, FOLDER, PRED, digest, read, check, save

OUT=FOLDER/"lab"
DATA_FILE=OUT/"DeltaKD-Training.npz"
BOOK=OUT/"Train-DeltaKD.ipynb"


def package():
    OUT.mkdir(exist_ok=True)
    check(read(PRED/"pool_1_weights.json")["sources"])
    with np.load(PRED/"pool_1_weights.npz") as fit:
        selected=fit["order"][0,:192]
        assert fit["seeds"][0]==71002
    train=read(DATA/"pool_1.json")
    source=np.array([("qqp","paws","redis").index(r["domain"]) for r in train])
    response=np.array([2*train[i]["y"]-1 for i in selected])
    def full(name):
        with np.load(CACHE/f"pool_1_{name}.npz") as f:
            return f["states"]
    with np.load(CACHE/"pool_1_teacher.npz") as f:
        np.savez_compressed(DATA_FILE,student=full("student"),reversed=full("reverse"),source=source,
            teacher=f["h"][:,:,1:4],teacher_scores=f["logits"],selected=selected,response=response)
    with np.load(DATA_FILE,allow_pickle=False) as f:
        assert set(f.files)=={"student","reversed","source","teacher","teacher_scores","selected","response"}
        assert all(f[k].dtype.kind in "ifu" for k in f.files)
        print("Training tensors",[(k,list(f[k].shape)) for k in f.files],DATA_FILE.stat().st_size,flush=True)


def notebook():
    source=Path("lab/learn.py").read_text()
    model=nb.v4.new_notebook()
    model.metadata.kernelspec={"name":"python3","display_name":"Python 3","language":"python"}
    model.metadata.colab={"name":BOOK.name}
    m,c=nb.v4.new_markdown_cell,nb.v4.new_code_cell
    model.cells=[
      m("# Train DeltaKD-20 from saved features\n"
        "**Feature-Aligned Knowledge Distillation for Efficient Instruction-Tuned Large Language Models**\n\n"
        "Run this private exercise on a fresh Google Colab **CPU** runtime. In Files, upload "
        "**DeltaKD-Training.npz** directly to /content before starting. Select Run all. The input contains "
        "training representations and exactly 192 selected answers from the independent pool. It has no "
        "question text or test key. Keep these model-derived data private.\n\n"
        "We already ran the teacher and student to collect the features. Here you rebuild the mapping "
        "and fit the small decision rules from the beginning. No base model download is needed."),
      c("import sys, hashlib, tempfile\nfrom pathlib import Path\n"
        "from importlib.util import find_spec\n"
        "if find_spec('google.colab') is None or not Path('/content').is_dir():\n"
        "    raise RuntimeError('Use a Google Colab runtime.')\n"
        "data_path=Path('/content/DeltaKD-Training.npz')\n"
        "if not data_path.exists():\n"
        "    raise FileNotFoundError('Upload DeltaKD-Training.npz in the Colab Files panel first.')\n"
        f"expected={digest(DATA_FILE)!r}\n"
        "with data_path.open('rb') as file:\n"
        "    assert hashlib.file_digest(file,'sha256').hexdigest()==expected\n"
        "print('Verified the training data.')"),
      m("## 1. Reconstruct the training procedure\n"
        "We align two student layers with three teacher layers and compare this with learning just from "
        "the teacher’s two answer scores. In both cases, only 64 selected labels per source are used to "
        "correct the readout. The student backbone stays frozen."),
      c(source),
      m("## 2. Fit the three decision rules\n"
        "The adaptive rule gives more weight to score transfer where the teacher more often got the "
        "training questions right. The probability of ranking first is an assumption in the rule. "
        "It does not estimate the chance of an individual prediction being right."),
      c("import time\nstart=time.monotonic()\n"
        "with np.load(data_path,allow_pickle=False) as training:\n"
        "    heads,stats=train(training)\n"
        "print(f'Fit completed in {time.monotonic()-start:.2f} s')\n"
        "for tag,hits,weight in zip(('QQP','PAWS','Redis'),stats['correct'],stats['weights']):\n"
        "    print(f'{tag:6}  teacher correct {hits:2}/64   score weight {weight:.3f}   feature weight {1-weight:.3f}')"),
      m("## 3. Export the fitted heads\n"
        "Every file stores weights for the three known sources and a pooled fallback. A single pair uses just "
        "one vector and one intercept with the 20-block base. Run the separate inference notebook for a live example. "
        "The selected draw is 71002. It is the first draw, chosen without reference to its test accuracy."),
      c("destination=Path(tempfile.mkdtemp(prefix='learned-',dir='/content'))\n"
        "export(heads,destination)\n"
        "for p in sorted(destination.glob('*.npz')):\n"
        "    print(p.name,p.stat().st_size,'bytes')\nprint('Output folder',destination)")
    ]
    for i,cell in enumerate(model.cells):
        cell.id=f"training-{i+1:02d}"
    nb.validate(model)
    nb.write(model,BOOK)


def verify():
    with tempfile.TemporaryDirectory() as folder:
        env={}
        book=nb.read(BOOK,as_version=4)
        nb.validate(book)
        src=Path("/content/DeltaKD-Training.npz")
        if src.exists():
            assert digest(src)==digest(DATA_FILE)
            remove=False
        else:
            src.symlink_to(DATA_FILE.resolve())
            remove=True
        begin=time.monotonic()
        try:
            for i,cell in enumerate(book.cells):
                if cell.cell_type=="code":
                    exec(compile(cell.source,"<training-cell-"+str(i)+">","exec"),env)
        finally:
            if remove:
                src.unlink()
        checked={}
        for tag in ("score","aligned","adaptive"):
            ref=PRED/f"pool_1_{tag}_64.npz"
            dest=env["destination"]/(tag+".npz")
            with np.load(dest) as f,np.load(ref) as z:
                delta=max(float(abs(f[k]-z[k]).max()) for k in ("w","bias"))
                assert int(f["depth"])==20 and delta<1.e-8
            checked[tag]=dict(source=digest(ref),rebuilt=digest(dest),difference=delta)
        with np.load(PRED/"pool_1_weights.npz") as f:
            err=float(abs(f["q_64"][0]-np.array(env["stats"]["weights"])).max())
            assert err<1.e-10
        report=dict(heads=checked,weight_error=err,labels=192,seconds=time.monotonic()-begin,
                    inputs=digest(DATA_FILE),notebook=digest(BOOK),implementation=digest("lab/learn.py"))
        save(OUT/"training_check.json",report)
        print("Verified against independent GPU implementation",checked,err,flush=True)


if __name__=="__main__":
    for name in sys.argv[1:]:
        {"package":package,"notebook":notebook,"verify":verify}[name]()
