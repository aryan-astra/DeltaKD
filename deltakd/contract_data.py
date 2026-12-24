"""Prepare the published TinkerBench contract task for a constrained Colab comparison.

The task's generator, source data and scorer are external. See CONTRACTS.md.
Fit the retrieval and representation models before reading any grading examples.
"""

import hashlib
import json
import re
import sys
from pathlib import Path
from random import Random

ROOT = Path("artifacts/tinker")
OUTPUT = ROOT / "run"
FILES = {
    "train": ("environment/data/train_contracts.jsonl", "b6d661fb51f294d06c0520dfd7772da524a929f1c0cf36d9474932ec66e6193b", 393),
    "dev": ("environment/workspace/dev.jsonl", "c4e32044143e842581f2a7524466fd087bca74564b8bf0ca1cc93a692ce59756", 372),
    "test": ("tests/items.jsonl", "e840a7536ee01efc476da0f4c9be1d1e23ebbc68bc99ddc5aed8f900a757af39", 1223),
}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(split):
    filename, h, n = FILES[split]
    path = ROOT / "build" / filename
    if sha(path) != h:
        raise ValueError(f"Changed {split} data")
    rows = read(path)
    if len(rows) != n:
        raise ValueError("Wrong row count")
    return rows


def read(path):
    return [json.loads(x) for x in path.read_bytes().splitlines()]


def save(path, rows):
    with path.open("x", encoding="utf8") as fp:
        for r in rows:
            print(json.dumps(r, allow_nan=False), file=fp)


def segments(text):
    """Split on sentence boundaries, retain exact offsets. Limit long paragraphs."""
    a = 0
    for m in re.finditer(r"\n+|(?<=[.!?])\s+(?=[A-Z0-9(\[])|\Z", text):
        b = m.start()
        while a < b and text[a].isspace():
            a += 1
        while a < b and text[b-1].isspace():
            b -= 1
        while a < b:
            end = b
            if b - a > 780:
                end = max(text.rfind(s, a + 420, a + 780) for s in (" ", ";", ","))
                end = a+780 if end < 0 else end+1
            if len(text[a:end].split()) >= 3:
                yield a, end
            a = end
        a = m.end()


def label(a, b, spans):
    overlaps = [max(0, min(b, y) - max(a, x)) for x, y in spans]
    if not any(overlaps):
        return 0
    return 1 if max(overlaps) >= 0.4 * (b-a) else -1


def definitions():
    js = json.loads((ROOT / "source/data/types.json").read_bytes())
    return {r["name"]: r["definition"] for r in js}


def prepare():
    import joblib
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.svm import LinearSVC

    OUTPUT.mkdir(exist_ok=True)
    source = [x for x in load("train") if not x["dev"]]
    if len(source) != 364:
        raise ValueError("Included development contracts")
    types = list(definitions())
    rng = Random(42)
    rng.shuffle(source)
    folds, texts, gold, doc_ids = [], [], [], []
    for i, doc in enumerate(source):
        for a, b in segments(doc["text"]):
            texts.append(doc["text"][a:b])
            gold.append([label(a, b, doc["labels"].get(t, [])) for t in types])
            folds.append(i % 2)
            doc_ids.append(i)
    folds = np.array(folds)
    y = np.asarray(gold, dtype=np.int8)
    del gold
    vectorizer = TfidfVectorizer(sublinear_tf=True, min_df=3, max_features=125000,
                                 ngram_range=(1, 2), dtype=np.float32)
    x = vectorizer.fit_transform(texts)
    print("Retrieval matrix", x.shape, x.nnz)
    models, pairs = [], []
    used = set()
    for j, name in enumerate(types):
        def fit(ids):
            ids = ids & (y[:, j] >= 0)
            return LinearSVC(C=1.0, class_weight={0: 1, 1: 6}, dual=True, tol=0.002,
                             random_state=42).fit(x[ids], y[ids, j])
        model = fit(np.ones(len(texts), dtype=bool))
        models.append(model)
        # Choose hard examples by document-held-out margins. Vocabulary uses training text only.
        oof = np.zeros(len(texts))
        for fold in (0, 1):
            val = folds == fold
            oof[val] = fit(~val).decision_function(x[val])
        pos, neg = [], []
        for i in np.argsort(-oof):
            if y[i, j] == -1 or (j, texts[i]) in used:
                continue
            used.add((j, texts[i]))
            (pos if y[i, j] else neg).append(int(i))
        rng.shuffle(pos)
        count = min(80, len(pos), len(neg))
        neg = neg[:count]
        rng.shuffle(neg)
        for p, n in zip(pos[:count], neg, strict=True):
            for i in (p, n):
                pairs.append(dict(family=name, linked=bool(y[i, j]), text=texts[i],
                                  margin=oof[i], document=doc_ids[i], index=i))
        print(j, name, count, "pairs")
    joblib.dump((vectorizer, models), OUTPUT / "retrieval.joblib")
    save(OUTPUT / "train.jsonl", pairs)
    print("Training decisions", len(pairs))


def candidates(item, vectorizer, model, k=4):
    """Only the section and requested clause are visible to retrieval."""
    import numpy as np

    spans = list(segments(item["text"]))
    if not spans:
        return []
    sentences = [item["text"][a:b] for a, b in spans]
    scores = model.decision_function(vectorizer.transform(sentences))
    return [dict(family=item["type"], text=sentences[i], margin=float(scores[i]),
                 start=spans[i][0], end=spans[i][1], item=item["id"])
            for i in np.argsort(-scores, kind="stable")[:k]]


def retrieve(split):
    import joblib

    if split == "test" and not (OUTPUT / "lock.json").exists():
        raise ValueError("Lock models before accessing grading inputs")
    types = list(definitions())
    vectorizer, models = joblib.load(OUTPUT / "retrieval.joblib")
    rows = load(split)
    if len(set(x["id"] for x in rows)) != len(rows):
        raise ValueError("Duplicate item")
    training = {r["title"] for r in load("train") if not r["dev"]}
    if any(r["contract"] in training for r in rows):
        raise ValueError("Overlapping contract")
    pool = []
    for r in rows:
        item = {k: r[k] for k in ("type", "text", "id")}
        pool.extend(candidates(item, vectorizer, models[types.index(r["type"])]))
    save(OUTPUT / (split + ".jsonl"), pool)
    print(split, len(pool), "candidates")


if __name__ == "__main__":
    if sys.argv[1:] == ["prepare"]:
        prepare()
        retrieve("dev")
    elif sys.argv[1:] == ["test"]:
        retrieve("test")
    else:
        raise SystemExit("Use prepare or test")
