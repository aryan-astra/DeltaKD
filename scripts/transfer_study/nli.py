"""An outside entailment reference. Give this model its own cost and supervision labels."""
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from components import read
from extra_models import ENTAIL
from large import source, verified, record
from student_space import labels


@torch.inference_mode()
def extract(tok, m, split):
    dest = Path(f"out/{split}_nli.npz")
    if verified(dest):
        return
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    src = source(split)
    rows = read(src)
    pairs = [(r[a], r[b]) for r in rows for a, b in [("a", "b"), ("b", "a")]]
    # Do not shorten any accepted pair for this reference.
    encoded = tok(*map(list, zip(*pairs)), padding=False, truncation=False, add_special_tokens=True)
    lengths = np.array([len(v) for v in encoded["input_ids"]])
    assert lengths.max() <= m.config.max_position_embeddings
    order = np.argsort(lengths, kind="stable")
    cls = np.empty((len(order), 768), np.float16) if split == "train" else None
    logits = np.empty((len(order), 3), np.float32)
    for start_at in range(0, len(order), 64):
        ix = order[start_at:start_at + 64]
        batch = tok.pad({k: [v[j] for j in ix] for k, v in encoded.items()},
                        pad_to_multiple_of=8, return_tensors="pt").to("cuda")
        output = m(**batch, output_hidden_states=cls is not None)
        logits[ix] = output.logits.float().cpu().numpy()
        if cls is not None:
            cls[ix] = output.hidden_states[-2][:, 0].cpu().numpy()
        if start_at % 6400 == 0:
            print(split, start_at, len(order), round(time.monotonic()-start, 1), flush=True)
    result = dict(logits=logits.reshape(-1, 2, 3), lengths=lengths.reshape(-1, 2))
    if cls is not None:
        result.update(cls=cls.reshape(-1, 2, 768))
    assert all(np.isfinite(x).all() for x in result.values())
    np.savez(dest, **result)
    record(dest, start, src, len(rows), lengths.sum(), model=ENTAIL,
           id2label=m.config.id2label, batch=64, precision=str(m.dtype))


def symmetric(split):
    l = np.load(f"out/{split}_nli.npz")["logits"].astype("d")
    evidence = l[:, :, [0, 2]] - l[:, :, 1:2]
    return np.column_stack([evidence.mean(1), abs(evidence[:, 0] - evidence[:, 1])])


def predict():
    # Four variables, with one common decision boundary across all seven sources.
    x = symmetric("train")
    z = StandardScaler().fit(x)
    mdl = LogisticRegression(C=1., max_iter=1000, tol=1e-9).fit(z.transform(x), labels("train"))
    assert mdl.classes_.tolist() == [-1, 1]
    w = mdl.coef_[0] / z.scale_
    b = mdl.intercept_[0] - z.mean_ @ w
    np.savez("fit/nli_classifier.npz", w=w, bias=b)
    for part in ("dev", "panel"):
        if Path(f"out/{part}_nli.npz").exists():
            a = symmetric(part)
            raw = a @ w + b
            assert np.allclose(raw, mdl.decision_function(z.transform(a)))
            np.save(f"out/{part}_nli_decision.npy", raw)
            if part == "dev":
                print("NLI development", np.mean((raw > 0) == (labels(part) > 0)), flush=True)


def main(parts):
    name, rev = ENTAIL
    kw = dict(revision=rev, local_files_only=True, trust_remote_code=False)
    tok = AutoTokenizer.from_pretrained(name, **kw)
    m = AutoModelForSequenceClassification.from_pretrained(
        name, **kw, use_safetensors=True, dtype=torch.float32).cuda().eval()
    assert [m.config.id2label[i].lower() for i in range(3)] == [
        "entailment", "neutral", "contradiction"]
    print("DeBERTa parameter count", sum(p.numel() for p in m.parameters()), flush=True)
    for part in parts:
        assert part in ("train", "dev", "panel")
        extract(tok, m, part)
    predict()


if __name__ == "__main__":
    main(sys.argv[1:])
