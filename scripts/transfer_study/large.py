"""Training-only complementary prompts for the stronger Qwen teacher and baseline evaluation."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from cohort_study import prompts
from components import read
from extra_models import LARGE
from items import encode, save
from preload import REVISIONS
from restore_study import fingerprint

ROLES = {"large": (LARGE, [18, 26, 32, 36]), "teacher": (REVISIONS["teacher"], [14, 20, 25, 28])}


def source(split):
    return Path("blind/cases.json") if split == "panel" else Path(f"run/{split}.json")


def verified(path):
    report = path.with_suffix(".json")
    if report.exists():
        info = read(report)
        assert fingerprint(path) == info["sha256"] and fingerprint(info["input"]) == info["source"]
        return True
    return False


def record(path, start, src, n, tokens, **meta):
    torch.cuda.synchronize()
    info = dict(n=n, tokens=int(tokens), seconds=time.monotonic() - start, input=str(src),
                source=fingerprint(src), sha256=fingerprint(path), gpu=torch.cuda.get_device_name(),
                allocated_mib=torch.cuda.max_memory_allocated()/2**20, **meta)
    save(path.with_suffix(".json"), info)
    print(path, info, flush=True)


@torch.inference_mode()
def extract(role, m, tok, split, batch_size):
    src, dest = source(split), Path(f"out/{split}_{role}.npz")
    if verified(dest):
        return
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    name, layers = ROLES[role]
    rows = read(src)
    seq = [encode(tok, q) for r in rows for q in prompts(r)]
    lengths = np.array([len(t) for t in seq])
    assert lengths.max() <= 160 and len(m.model.layers) == layers[-1]
    ids = [tok.encode(c, add_special_tokens=False) for c in ["No", "Yes"]]
    assert all(len(k) == 1 for k in ids)
    outs = m.lm_head.weight[[k[0] for k in ids]].float()
    order = np.argsort(lengths, kind="stable")
    scores = np.empty((len(seq), 2), dtype="f")
    feat = split == "train"
    states = np.empty((len(seq), 4, m.config.hidden_size), dtype=np.float16) if feat else None
    hidden = {}

    def collect(k):
        def hook(layer, inputs, output):
            hidden[k] = output[:, -1, :].contiguous()
        return hook

    hooks = [m.model.layers[k - 1].register_forward_hook(collect(k)) for k in layers[:-1]] if feat else []
    try:
        for i in range(0, len(order), batch_size):
            ix = order[i:i + batch_size]
            length = int((max(lengths[ix]) + 7)//8)*8
            batch = torch.tensor([[tok.pad_token_id]*(length - len(seq[j])) + seq[j] for j in ix],
                                 device="cuda")
            mask = (torch.arange(length, device="cuda")[None] >=
                    length - torch.tensor(lengths[ix], device="cuda")[:, None]).long()
            h = m.model(input_ids=batch, attention_mask=mask, use_cache=False,
                        position_ids=(mask.cumsum(1)-1).clamp_min(0)).last_hidden_state[:, -1, :].contiguous()
            scores[ix] = (h.float() @ outs.T).cpu().numpy()
            if feat:
                hidden[layers[-1]] = h
                states[ix] = torch.stack([hidden[k] for k in layers], 1).cpu().numpy()
            if i % (batch_size * 60) == 0:
                print(role, split, i, len(order), round(time.monotonic() - start, 2), flush=True)
                assert np.isfinite(scores[ix]).all()
    finally:
        for hook in hooks:
            hook.remove()
    assert np.isfinite(scores).all()
    result = dict(logits=scores.reshape(-1, 2, 2), lengths=lengths.reshape(-1, 2))
    if feat:
        assert np.isfinite(states).all()
        result.update(h=states.reshape(len(rows), 2, 4, -1), readout=outs.cpu().numpy())
    np.savez(dest, **result)
    record(dest, start, src, len(rows), lengths.sum(), model=name, taps=layers if feat else [],
           words=["No", "Yes"], ids=ids, batch=batch_size)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("role", choices=list(ROLES))
    parser.add_argument("splits", nargs="+", choices=["train", "dev", "panel"])
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()
    torch.set_num_threads(2)
    (model, rev), _ = ROLES[args.role]
    kw = dict(revision=rev, local_files_only=True, trust_remote_code=False)
    tok = AutoTokenizer.from_pretrained(model, **kw)
    net = AutoModelForCausalLM.from_pretrained(model, **kw, dtype=torch.float16,
        attn_implementation="sdpa", use_safetensors=True, device_map={"": "cuda:0"}).eval()
    for split in args.splits:
        extract(args.role, net, tok, split, args.batch)


if __name__ == "__main__":
    main()
