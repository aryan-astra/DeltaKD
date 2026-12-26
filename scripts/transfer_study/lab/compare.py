"""Build the standalone comparison notebook. The embedded files contain eight tiny readouts."""
import base64
from pathlib import Path
import json
import sys
import zipfile

import nbformat as nb
import numpy as np

from confirmation.common import FOLDER,PRED,read,digest,check,save
from confirmation.compile import RELEASE
from demo_bundle import SETUP

OUT=FOLDER/"lab"
PACKAGE=OUT/"Compare-DeltaKD.zip"
BOOK=OUT/"Compare-DeltaKD.ipynb"

LOAD='''#@title Load the 20-block Qwen student once
import numpy as np
if "model" in globals():
    del model
    torch.cuda.empty_cache()
model = delta.Delta("pool_1_adaptive_64")
readouts = {}
for name in sorted(folder.glob("*.npz")):
    with np.load(name,allow_pickle=False) as pack:
        assert int(pack["depth"])==20
        readouts[name.stem] = (torch.tensor(pack["w"],device="cuda"),
                               torch.tensor(pack["bias"],device="cuda"))
print("Ready. Loaded", len(readouts), "trained decision rules.")'''

FUNC='''#@title Compare all four rules on the same student features
@torch.inference_mode()
def compare(first, second, are_questions=False, domain="other", pool="pool_1"):
    g = delta.DOMAINS.index(domain)
    tok = model.tokenizer
    seq = delta.tokens(tok,first,second,are_questions or domain=="qqp")
    model.captured.clear()
    z = model.model(**delta.pad([seq],tok.pad_token_id)).last_hidden_state[:,-1,:]
    vector = torch.cat([model.captured[14],z],dim=1).double()
    model.captured.clear()
    values={}
    for k in ("adaptive","aligned","score","third"):
        w,b = readouts[f"{pool}_{k}_64"]
        margin = float(((vector*w[g]).sum()+b[g]).item())
        if not np.isfinite(margin):
            raise FloatingPointError(k)
        values[k] = margin
    return values

def show(pair):
    names={"adaptive":"Training-based mix", "aligned":"DeltaKD-20", "score":"Teacher scores only",
           "third":"Fixed mix"}
    for k,v in pair.items():
        message="Same meaning" if v>0 else "Different meaning"
        print(f"{names[k]:22}  {message:18}  {v:+.5f}")'''

FORM='''#@title Enter your own pair
first = "Where can I update my address?" #@param {type:"string"}
second = "How can I change my address?" #@param {type:"string"}
are_questions = True #@param {type:"boolean"}
domain = "other" #@param ["other", "qqp", "paws", "redis"]
pool = "pool_1" #@param ["pool_1", "existing"]
show(compare(first,second,are_questions,domain,pool))'''

DEMO='''#@title Try two difficult examples
for a,b,question in [
    ("The shop opened in June.","The shop closed in June.",False),
    ("How do I amend the conference date on my ticket?",
     "How can I change which day my conference ticket is valid?",True)]:
    print(a)
    print(b)
    show(compare(a,b,question))
    print()'''


def bundle():
    OUT.mkdir(exist_ok=True)
    files=[Path("package/delta.py"),Path("package/versions.txt")]
    for pool in ("existing","pool_1"):
        check(read(PRED/f"{pool}_export.json")["files"])
        files.extend([PRED/f"{pool}_{k}_64.npz" for k in RELEASE])
    with zipfile.ZipFile(PACKAGE,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p,arcname=p.name)
    with zipfile.ZipFile(PACKAGE) as z:
        assert not z.testzip() and all(z.read(p.name)==p.read_bytes() for p in files)
    names=[p.name for p in files]
    data=base64.b64encode(PACKAGE.read_bytes()).decode()
    code=(f"#@title Verify the embedded inference package\nALLOWED={names!r}\n"
          f"ARCHIVE_HASH={digest(PACKAGE)!r}\nARCHIVE_DATA={data!r}\n"+SETUP)
    book=nb.v4.new_notebook()
    book.metadata.kernelspec={"name":"python3","language":"python","display_name":"Python 3"}
    book.metadata.accelerator="GPU"
    book.metadata.colab={"name":BOOK.name}
    m,c=nb.v4.new_markdown_cell,nb.v4.new_code_cell
    book.cells=[
        m("# DeltaKD-20 · Compare two texts\n"
          "**Feature-Aligned Knowledge Distillation for Efficient Instruction-Tuned Large Language Models**\n\n"
          "Open in Google Colab. Select a GPU runtime, run all cells once, then edit the pair below. "
          "The notebook contains eight small decision rules. It downloads the pinned public "
          "[Qwen3-0.6B backbone](https://huggingface.co/Qwen/Qwen3-0.6B) once. The teacher stays offline. "
          "Warnings about unused later layers are expected.\n\n"
          "This prototype classifies English text pairs. It can be wrong. It cannot generate answers or "
          "establish that a stored response is safe to reuse. Avoid personal or confidential text."),
        c(code),c(LOAD),c(FUNC),
        m("## What the four rows mean\n"
          "- **Training-based mix** uses teacher reliability during training to blend score and feature transfer.\n"
          "- **DeltaKD-20** is the original feature-alignment method with a small score prior.\n"
          "- **Teacher scores only** uses the teacher’s responses without hidden features.\n"
          "- **Fixed mix** assigns one third of the weight to scores.\n\n"
          "Keep **other** for your own text. Without a known training source, the first and last rows "
          "use the same fixed mix. Pick **qqp**, **paws** or **redis** only for examples from that source. "
          "Use **pool_1** for the fresh training sample or **existing** for the earlier sample. Both use "
          "the first fixed draw of 64 labels per source. The signed margin is positive for a match. Its "
          "magnitude is not a probability and the scales differ across rows."),
        c(FORM),c(DEMO),
        m("## Limits\nEach row uses the same pass through the first 20 blocks. "
          "The training and timing reports use separate evaluations. This live demo runs one pair at a "
          "time. A small number of answers can change when numerical precision, batch shape or hardware "
          "changes. Inputs longer than 160 tokens including the prompt are rejected.")
    ]
    for i,cell in enumerate(book.cells):
        cell.id=f"compare-{i+1:02d}"
    nb.validate(book)
    nb.write(book,BOOK)
    print("Packaged",BOOK,digest(BOOK),flush=True)


def verify():
    book=nb.read(BOOK,as_version=4)
    nb.validate(book)
    env={}
    for i,cell in enumerate(book.cells):
        if cell.cell_type=="code":
            exec(compile(cell.source,"<notebook-"+str(i)+">","exec"),env)
    a,b=env["first"],env["second"]
    cases=[]
    for pool in ("existing","pool_1"):
        for domain in ("other","qqp","paws","redis"):
            values=env["compare"](a,b,True,domain,pool)
            assert len(values)==4 and all(np.isfinite(v) for v in values.values())
            if domain=="other":
                assert abs(values["adaptive"]-values["third"])<1.e-9
            if pool=="pool_1":
                ref=env["model"].predict(a,b,True,domain)
                assert abs(values["adaptive"]-ref["margin"])<1.e-9
            cases.append(dict(pool=pool,domain=domain,margins=values))
    save(OUT/"demo_check.json",dict(notebook=digest(BOOK),package=digest(PACKAGE),examples=cases))
    print("All notebook cells executed. Checked",len(cases),"combinations of training pool and source.")


if __name__=="__main__":
    for a in sys.argv[1:]:
        {"bundle":bundle,"verify":verify}[a]()
