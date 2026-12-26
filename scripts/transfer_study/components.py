"""Build text components before filtering, including every edge of each source table."""
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import random
import zipfile

import pyarrow.parquet as pq

from restore_study import fingerprint
from sample import FIELDS, history, sig
from tables_study import HERE

SEED = 390611
BASE = Path("blind")


def read(p):
    return json.loads(Path(p).read_text())


def token(s):
    return sha256(s.encode()).digest()[:16]


def key(s):
    return token(sig(s or ""))


BLANK = key("")


def exposures():
    used = history()
    with zipfile.ZipFile("../previous.zip") as f:
        for r in json.loads(f.read("results/source.json")):
            used.update(sig(s.partition(": ")[2]) for s in r["prompts"][0].splitlines()[:-1])
    for split in ("train", "dev", "test"):
        for r in read(f"run/{split}.json"):
            used.update((sig(r["a"]), sig(r["b"])))
    return {token(s) for s in used if s}


class Components:
    def __init__(self):
        self.p = {}

    def root(self, v):
        p = self.p
        while p[v] != v:
            p[v] = p[p[v]]
            v = p[v]
        return v

    def add(self, a, b):
        if BLANK in (a, b):
            return
        self.p.setdefault(a, a)
        self.p.setdefault(b, b)
        x, y = self.root(a), self.root(b)
        if x != y:
            self.p[max(x, y)] = min(x, y)


def external():
    with (HERE / "mqp").open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
        assert len(rows) == 3048
        for i, (author, a, b, y) in enumerate(rows):
            yield "mqp", i, a, b, int(y), author
    stsh = pq.read_table(HERE / "stsh").to_pylist()
    assert len(stsh) == 338
    for i, r in enumerate(stsh):
        yield "stsh", i, r["sentence1"], r["sentence2"], int(r["paraphrase"]), None
    with zipfile.ZipFile(HERE / "pit") as f:
        path = "SemEval-PIT2015-github/data/test."
        texts, labels = [f.read(path + s).decode("utf-8-sig").splitlines() for s in ("data", "label")]
        assert len(texts) == len(labels) == 972
        for i, (line, label) in enumerate(zip(texts, labels, strict=True)):
            topic, _, a, b, score, _, _ = line.split("\t")
            y = {"true": 1, "----": -1, "false": 0}[label.split("\t")[0].lower()]
            assert y == (-1 if int(score) == 3 else int(int(score) > 3))
            yield "pit", i, a, b, y, topic
    n = 0
    for i, line in enumerate((HERE / "opus").read_text().splitlines()):
        r = json.loads(line)
        if r["lang"] == "en":
            n += 1
            score = float(r["annot_score"])
            y = 1 if score >= 3 else 0 if score <= 2 else -1
            yield "opus", i, r["sent1"], r["sent2"], y, None
    assert n == 1445


def graph():
    files = read(BASE / "releases.json")
    assert all(fingerprint(HERE / k) == v["sha256"] for k, v in files.items())
    pool = Components()
    ext = list(external())
    print("External counts", Counter((g, y) for g, _, _, _, y, _ in ext), flush=True)
    for _, _, a, b, _, _ in ext:
        pool.add(key(a), key(b))
    rng = random.Random(SEED)
    choices = []
    for name in ("qqp-test", "paws-test", "paws-validation", "redis-test",
                 "qqp-train", "paws-train", "redis-train"):
        group, split = name.split("-")
        table = pq.ParquetFile(HERE / name)
        n = table.metadata.num_rows
        inds = set(rng.sample(range(n), min(n, 100000)))
        sample = []
        offset = 0
        a0, b0 = FIELDS[group]
        for batch in table.iter_batches(batch_size=16384, columns=[a0, b0, "label"]):
            data = batch.to_pydict()
            for a, b, y in zip(data[a0], data[b0], data["label"], strict=True):
                ka, kb = key(a), key(b)
                pool.add(ka, kb)
                if offset in inds and ka != kb and BLANK not in (ka, kb):
                    sample.append((group, offset, a, b, int(y), split))
                offset += 1
        assert offset == n
        rng.shuffle(sample)
        choices.extend(sample)
        print(name, offset, len(sample), len(pool.p), flush=True)
    old = exposures()
    blocked = {pool.root(t) for t in old if t in pool.p}
    print("Historical", len(old), "blocked", len(blocked), flush=True)
    report = dict(vertices=len(pool.p), old=len(old), blocked=len(blocked))
    def pack(row):
        g, i, a, b, y, aux = row
        ka, kb = key(a), key(b)
        if ka == kb or BLANK in (ka, kb):
            return None
        root = pool.root(ka)
        assert root == pool.root(kb)
        if root in blocked:
            return None
        return [g, i, " ".join(a.split()), " ".join(b.split()), y, aux, root.hex()]

    for part, src in [("main", choices), ("outside", ext)]:
        dest = Path(part + "_candidates.jsonl")
        with dest.open("w") as f:
            for row in src:
                ready = pack(row)
                if ready:
                    f.write(json.dumps(ready) + "\n")
        report[part] = dict(rows=len(src), digest=fingerprint(dest))
    (BASE / "graph.json").write_text(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    graph()
