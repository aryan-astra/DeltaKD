"""Replay fixed development-selected adapters and put identical probes on every model."""
import json
from pathlib import Path
import time

import numpy as np
import torch
from safetensors.torch import load_file

import adapter
from capture import load_model
from components import read
from items import save
from prefix import SPLIT
from replicate import SEEDS, ARMS, model_dir
from restore_study import fingerprint
from student_space import (MAIN, design, tensor, groups, labels, index, full_ridge,
                           export_np, cache)

DEST = Path("out/adapter")
FORMATS = (("matched", "pool", 28, "both", .025),
           ("ordered", "pool", 25, "strong", .025))


def id_for(row):
    return MAIN.index(row["domain"]) if row["domain"] in MAIN else 3


def fit_heads(tensors, panel, domains, y):
    """Retrain the same low-parameter label head regardless of the preceding adapter."""
    out = {}
    for name, mode, depth, order, lam in FORMATS:
        m, d, dev, scale = design(tensors, mode, depth, order)
        w = full_ridge(m, d, y, lam)
        z = scale.encode(panel, domains)
        coef, bias = scale.fold(w)
        out.update({name: export_np(z @ w).ravel(), name + "_dev": export_np(dev @ w).ravel(),
                    name + "_w": export_np(coef[:, :, 0]), name + "_bias": export_np(bias.ravel())})
    return out


@torch.inference_mode()
def taps(net, part, cache_obj, head, h14):
    """Use cached layer 14 and live 20, 25 and the post-norm 28, including both training orders."""
    net.eval()
    n = len(cache_obj.lengths)
    result = torch.empty((n, 4, 1024), dtype=torch.float16, device="cuda")
    result[:, 0] = h14
    margins = torch.empty(n, device="cuda")
    hidden = {}

    def at(k):
        def capture(module, inputs, out):
            hidden[k] = out[:, -1, :].contiguous()
        return capture

    hooks = [net.layers[k-1-SPLIT].register_forward_hook(at(k)) for k in (20, 25)]
    try:
        for ix in adapter.batches(cache_obj.lengths):
            s, final = adapter.forward(net, cache_obj.batch(ix), head)
            result[ix, 1] = hidden[20]
            result[ix, 2] = hidden[25]
            result[ix, 3] = final.half()
            margins[ix] = s
    finally:
        for hook in hooks:
            hook.remove()
    assert torch.isfinite(result).all() and torch.isfinite(margins).all()
    return result.to(torch.float64), export_np(margins).astype("d")


def offsets(train, outputs, domains):
    mu = np.array([train[groups("train") == g].mean() for g in range(3)] + [train.mean()])
    return outputs - mu[domains], mu


def main():
    DEST.mkdir(exist_ok=True)
    assert read("out/panel_prefix.json")["sha256"] == fingerprint("panel.npy")
    hashes = read("fit/prefix_audit.json")
    for split in hashes:
        assert hashes[split]["prefix_sha256"] == fingerprint(split+".npy")
    names = ["train", "reverse", "dev", "panel"]
    cs = {p: adapter.Cached(p) for p in names[:3]}
    adapter.ROOT = Path("out")
    cs["panel"] = adapter.Cached("panel")
    dev_y = labels("dev")
    gold = tensor(labels("train"))[:, None]
    domains = np.array([id_for(r) for r in read("blind/cases.json")])
    model, _ = load_model("student")
    head = adapter.readout(model)
    net = model.model
    params = adapter.attach(net)
    net.layers = net.layers[SPLIT:]
    frozen = {p: tensor(cache(p, "out" if p == "panel" else "run"), torch.float16) for p in names}
    # Score the frozen counterpart through the identical prefix and suffix implementation.
    jobs = [(0, "frozen")] + [(seed, k) for seed in SEEDS for k in ARMS]
    for seed, arm in jobs:
        path = DEST / f"{seed}_{arm}.npz"
        if path.with_suffix(".json").exists():
            assert fingerprint(path) == read(path.with_suffix(".json"))["scores"]
            continue
        start = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        info = dict(seed=seed, method=arm)
        if seed:
            source = model_dir(seed)
            sel = read(source / "selection.json")["models"][arm]
            chk = source / Path(sel["checkpoint"]).name
            assert fingerprint(chk) == sel["digest"]
            info.update(adapter=sel)
            adapter.restore(params, load_file(chk))
        states, raw = {}, {}
        for part in names:
            states[part], raw[part] = taps(net, part, cs[part], head, frozen[part][:, 0])
        if seed:
            old = np.load(source / f"{arm}_{sel['epoch']}_dev.npy")
            gap = float(np.abs(raw["dev"] - old).max())
            assert np.array_equal(old > 0, raw["dev"] > 0)
            assert abs(((raw["dev"] > 0) == (dev_y > 0)).mean() - sel["accuracy"]) < 1e-12
            info["max_replay_change"] = gap
        else:
            for part in names:
                h = frozen[part][:, -1].float() @ head / 2
                corr = float(np.corrcoef(raw[part], export_np(h))[0, 1])
                assert corr > .999
                info["corr_" + part] = corr
        scores = fit_heads([states[p] for p in names[:3]], states["panel"], domains, gold)
        adj, mu = offsets(raw["train"], raw["panel"], domains)
        scores.update(direct=raw["panel"], dev=raw["dev"], adj=adj, mu=mu,
                      train=raw["train"], reverse=raw["reverse"])
        assert all(np.isfinite(x).all() for x in scores.values())
        np.savez(path, **scores)
        info.update(seconds=time.monotonic()-start, scores=fingerprint(path),
                    peak_mib=torch.cuda.max_memory_allocated()/2**20)
        save(path.with_suffix(".json"), info)
        print("Replay", seed, arm, round(info["seconds"], 1), info["scores"], flush=True)
        del states, raw


if __name__ == "__main__":
    main()
