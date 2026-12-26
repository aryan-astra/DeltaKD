"""Build a private Colab demo with one embedded public-source inference module and six heads."""
import base64
import hashlib
import importlib
import json
from pathlib import Path
import sys
import tempfile
import zipfile

import nbformat as nb
from restore_study import fingerprint

ARCHIVE = Path("DeltaKD20.zip")
NOTEBOOK = Path("DeltaKD20.ipynb")
ROOT = Path("package")
FILES = ["delta.py", "models.json", "versions.txt"]
PROMPT = '''#@title Compare two English texts
first = "Where can I update my address?" #@param {type:"string"}
second = "How can I change my address?" #@param {type:"string"}
are_questions = True #@param {type:"boolean"}
domain = "other" #@param ["other", "qqp", "paws", "redis"]

result = model.predict(first, second, are_questions or domain == "qqp", domain)
print("Same meaning" if result["same_meaning"] else "Different meaning")
print("Signed margin", round(result["margin"], 5), "using", result["blocks"], "blocks")'''
SETUP = '''import base64, hashlib, importlib.util, sys, tempfile, zipfile
from pathlib import Path
import torch
from importlib.util import find_spec

if not torch.cuda.is_available() or find_spec("google.colab") is None:
    raise RuntimeError("Use Google Colab with a GPU runtime.")
folder = Path(tempfile.mkdtemp(prefix="deltakd-", dir="/content"))
bundle = folder / "DeltaKD20.zip"
bundle.write_bytes(base64.b64decode(ARCHIVE_DATA, validate=True))
assert hashlib.sha256(bundle.read_bytes()).hexdigest() == ARCHIVE_HASH
with zipfile.ZipFile(bundle) as z:
    assert set(z.namelist()) == set(ALLOWED)
    assert all(Path(n).name == n for n in z.namelist())
    z.extractall(folder)
module = importlib.util.spec_from_file_location("deltakd_inference", folder / "delta.py")
delta = importlib.util.module_from_spec(module)
module.loader.exec_module(delta)
print("Ready on", torch.cuda.get_device_name())'''
LOAD = '''#@title Load the small model
head = "delta20" #@param ["delta20", "delta20_256", "large20", "gold20", "ordered25", "ordered28"]
if "model" in globals():
    del model
    torch.cuda.empty_cache()
model = delta.Delta(head)
print("Loaded", head, "with", model.depth, "transformer blocks")'''
DEMO = '''#@title Inspect one sentence pair and one harder question pair
checks = [
    ("The shop opened in June.", "The shop closed in June.", False),
    ("How do I amend the conference date on my ticket?",
     "How can I change which day my conference ticket is valid?", True)
]
for a, b, is_question in checks:
    print(a, "/", b)
    print(model.predict(a, b, is_question))'''


def bundle():
    manifest = json.loads((ROOT/"models.json").read_text())
    for tag, record in manifest.items():
        assert fingerprint(ROOT/(tag+".npz")) == record["sha256"]
    files = FILES + [tag+".npz" for tag in manifest]
    assert len(files)==9
    with zipfile.ZipFile(ARCHIVE, "w", zipfile.ZIP_DEFLATED) as z:
        for name in files:
            z.write(ROOT / name, name)
        z.write("INFERENCE.md", "README.md")
    with zipfile.ZipFile(ARCHIVE) as z:
        assert z.testzip() is None
        assert all(z.read(f)==(ROOT/f).read_bytes() for f in files)
    return files + ["README.md"]


def notebook():
    files = bundle()
    archive = base64.b64encode(ARCHIVE.read_bytes()).decode()
    sha = fingerprint(ARCHIVE)
    contents = (f"#@title Load the verified readouts and inference code\n"
                f"ALLOWED = {files!r}\nARCHIVE_HASH = {sha!r}\nARCHIVE_DATA = {archive!r}\n"+SETUP)
    doc = nb.v4.new_notebook()
    doc.metadata.kernelspec = dict(name="python3", display_name="Python 3", language="python")
    doc.metadata.accelerator = "GPU"
    doc.metadata.colab = dict(name=NOTEBOOK.name)
    cells = [
        nb.v4.new_markdown_cell(
            "# DeltaKD · Do these two texts mean the same thing?\n\n"
            "Run this notebook in Google Colab with a **GPU**. A T4 is sufficient. "
            "Load once and edit the two text fields below. The first run downloads the pinned "
            "[Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) weights. No teacher is called.\n\n"
            "The bundle contains the readouts and the inference code. "
            "It has no training records. The tests used a 160-token limit including the prompt."),
        nb.v4.new_code_cell(contents),
        nb.v4.new_markdown_cell(
            "### Choose a model\n\n"
            "**delta20** is the 20-block feature-transfer model, fixed draw 61002 and 64 labels "
            "per source. **delta20_256** has 256 per source. **large20** replaces the teacher with "
            "a 4B model. **gold20** uses 256 labels without a teacher. **ordered25** and "
            "**ordered28** use all labels and learn from both orders. "
            "Unused later layers in the load report are expected."),
        nb.v4.new_code_cell(LOAD),
        nb.v4.new_markdown_cell(
            "### Try your own pair\n\nLeave the source as **other** for your own examples. "
            "Tick the question option if the pair asks two questions. "
            "A positive margin means the classifier thinks the meanings match. "
            "Magnitude is not a probability. Small margins can flip with numerical precision."),
        nb.v4.new_code_cell(PROMPT),
        nb.v4.new_markdown_cell(
            "### Check a possible failure\n\nLook for the changed verb in the first pair. "
            "For the second, decide whether both questions could have the same answer. "
            "This research model can reject valid rewrites or accept a changed fact. "
            "Do not rely on it to make high-stakes decisions."),
        nb.v4.new_code_cell(DEMO)]
    for i, cell in enumerate(cells):
        cell.id = f"delta-{i:02d}"
        if cell.cell_type=="code":
            cell.metadata.cellView = "form"
    doc.cells = cells
    nb.validate(doc)
    nb.write(doc, NOTEBOOK)
    print(sha, fingerprint(NOTEBOOK), "bundle and notebook ready", flush=True)


def check():
    doc = nb.read(NOTEBOOK, as_version=4)
    nb.validate(doc)
    ctx = {"__name__": "__main__"}
    for j, cell in enumerate(doc.cells):
        if cell.cell_type=="code":
            exec(compile(cell.source, f"<ColabCell-{j}>", "exec"), ctx)
    assert ctx["model"].depth==20 and ctx["result"]["blocks"]==20
    folder = ctx["folder"]
    assert fingerprint(folder/"delta.py")==fingerprint(ROOT/"delta.py")
    for name in ctx["ALLOWED"]:
        if name!="README.md":
            assert fingerprint(folder/name)==fingerprint(ROOT/name)
    print("Verified extracted package and executed form cells on Colab", flush=True)


if __name__ == "__main__":
    {"bundle": notebook, "check": check}[sys.argv[1]]()
