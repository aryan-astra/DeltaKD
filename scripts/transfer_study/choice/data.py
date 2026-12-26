"""A disjoint choice panel, without using supporting facts or any held-out outcome."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
import zipfile

from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq
import requests
from transformers import AutoTokenizer

from components import exposures, key, read
from items import encode, save
from preload import REVISIONS
from restore_study import fingerprint
from sample import sig

ROOT = Path("mc")
DATASETS = {
    "qasc": ("allenai/qasc", "a34ba204eb9a33b919c10cc08f4f1c8dae5ec070", 8),
    "csqa": ("tau/commonsense_qa", "94630fe30dad47192a8546eb75f094926d47e155", 5),
    "social": ("https://storage.googleapis.com/ai2-mosaic/public/socialiqa/socialiqa-train-dev.zip",
               "ee073914a0fc33265cfbcfc50ec20df9b2e07809c3f420f599138d1f394ef5c3", 3),
}
HISTORY = "9bc616c68c4e283044087028991b76a2f4928aac44a72466d127cca72cd80644"
LETTERS = "ABCDEFGH"
SEED = 230241
COUNT = 768


def tables(group, split, log):
    repo, rev, _ = DATASETS[group]
    if group == "social":
        p = Path("../social.zip")
        if not p.exists():
            r = requests.get(repo, timeout=90)
            r.raise_for_status()
            p.write_bytes(r.content)
        assert fingerprint(p) == rev
        log[group] = rev
        sub = "dev" if split == "validation" else split
        with zipfile.ZipFile(p) as z:
            stem = f"socialiqa-train-dev/{sub}"
            rows = [json.loads(s) for s in z.read(stem+".jsonl").splitlines()]
            y = [int(s)-1 for s in z.read(stem+"-labels.lst").splitlines()]
        assert len(rows) == (1954 if sub == "dev" else 33410)
        return [(r["context"], r["question"], [r["answer"+a] for a in LETTERS[:3]], label)
                for r, label in zip(rows, y, strict=True)]
    p = hf_hub_download(repo, f"data/{split}-00000-of-00001.parquet", revision=rev, repo_type="dataset")
    log[group+"/"+split] = fingerprint(p)
    rows = pq.read_table(p, columns=["question", "choices", "answerKey"]).to_pylist()
    return [("", r["question"], r["choices"]["text"], r["choices"]["label"].index(r["answerKey"]))
            for r in rows]


def prompt(row, step):
    opts = row["options"]
    ordered = opts[step:] + opts[:step]
    choices = "\n".join(f"{letter}. {word}" for letter, word in zip(LETTERS, ordered))
    return (row["question"] + "\n" + choices +
            "\nChoose the best answer. Reply with the option letter only.")


def previous():
    path = Path("../science_history.zip")
    assert fingerprint(path) == HISTORY
    known = exposures()
    with zipfile.ZipFile(path) as z:
        for s in ("train", "validation", "test", "replica", "story"):
            for row in json.loads(z.read("artifacts/signal/"+s+".json")):
                known.add(key(row["question"]))
    for r in read("blind/cases.json"):
        known.update([key(r["a"]), key(r["b"])])
    return known


def clean(s):
    return " ".join((s or "").split())


def panel():
    name, rev = REVISIONS["student"]
    tok = AutoTokenizer.from_pretrained(name, revision=rev, local_files_only=True)
    history = previous()
    used, contexts = set(), set()
    log = {}
    packets, truths, files = {}, {}, {}
    for split in ("validation", "train"):
        for g, (_, _, n) in DATASETS.items():
            data = tables(g, split, log)
            selected, labels = [], []
            ignored = Counter()
            order = list(range(len(data)))
            random.Random(f"{g}/{split}/{SEED}").shuffle(order)
            for i in order:
                c, q, options, y = data[i]
                c, q = clean(c), clean(q)
                q = (c+"\n"+q) if c else q
                a = [clean(x) for x in options]
                if len(a) != n or not 0 <= y < n:
                    ignored["shape"] += 1
                    continue
                if any("<|" in v or "|>" in v or not sig(v) for v in [q, *a]):
                    ignored["input"] += 1
                    continue
                if len(set(map(sig, a))) != n:
                    ignored["ambiguous"] += 1
                    continue
                k = key(q)
                if k in history or (c and key(c) in history):
                    ignored["history"] += 1
                    continue
                if k in used or (c and key(c) in contexts):
                    ignored["seen"] += 1
                    continue
                perm = list(range(n))
                random.Random(f"delta-choice/{SEED}/"+sig(q)).shuffle(perm)
                row = dict(id=i, domain=g, question=q, options=[a[j] for j in perm])
                if max(len(encode(tok, prompt(row, j))) for j in (0, 1)) > 192:
                    ignored["length"] += 1
                    continue
                used.add(k)
                if c:
                    contexts.add(key(c))
                selected.append(row)
                labels.append(perm.index(y))
                if split == "train" and len(selected) == COUNT:
                    break
            assert len(selected) == COUNT if split == "train" else len(selected) >= 300
            tag = g+"_"+split
            packets[tag] = selected
            truths[tag] = labels
            files[tag] = dict(kept=len(selected), total=len(data), removed=ignored)
            print(tag, files[tag], flush=True)
    for k in packets:
        save(ROOT / (k+".json"), packets[k])
        save(ROOT / (k+"_key.json"), truths[k])
    names = list(ROOT.glob("*_train*.json")) + list(ROOT.glob("*_validation*.json"))
    save(ROOT / "release.json", dict(sources=DATASETS, seed=SEED, raw=log, counts=files,
         history=HISTORY, files={str(p): fingerprint(p) for p in names + [Path("choice/PLAN.md"),
                                                                      Path("choice/data.py")]}))
    print("Choice sample", fingerprint(ROOT / "release.json"))


if __name__ == "__main__":
    panel()
