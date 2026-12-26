"""Randomized paired CUDA measurements of physically truncated encoder + readout."""
import csv
import json
from pathlib import Path
import random
import statistics
import subprocess
import time

import numpy as np
import torch

from package.delta import Delta, pad, tokens, DOMAINS
from restore_study import fingerprint

HEADS = ("delta20", "ordered25", "ordered28")


def gpu():
    text = subprocess.check_output([
        "nvidia-smi", "--query-gpu=name,clocks.sm,power.draw,temperature.gpu,memory.used",
        "--format=csv,noheader,nounits"], text=True)
    return text.strip()


def latency():
    torch.set_num_threads(2)
    meta = dict(gpu=gpu(), models={})
    models = {}
    torch.cuda.synchronize()
    for name in HEADS:
        begin = time.monotonic()
        model = Delta(name, offline=True)
        torch.cuda.synchronize()
        models[name] = model
        params = sum(p.numel() for p in model.model.parameters())
        size = sum(p.numel()*p.element_size() for p in model.model.parameters())
        fields = dict(params=params, weight_bytes=size, layers=len(model.model.layers),
                      seconds_to_load=time.monotonic()-begin, head_bytes=Path(f"package/{name}.npz").stat().st_size)
        print(name, fields, flush=True)
        meta["models"][name] = fields
    tok = models[HEADS[0]].tokenizer
    rows = json.loads(Path("run/dev.json").read_text())
    ids = [tokens(tok, r["a"], r["b"], r["domain"] == "qqp") for r in rows]
    groups = [DOMAINS.index(r["domain"]) for r in rows]
    s = np.argsort([len(x) for x in ids], kind="stable").reshape(24, 32)
    rng = random.Random(4389)
    summary = []
    with open("out/latency.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["batch", "round", "stratum", "head", "position", "padded", "tokens",
                         "ms", "active_plus_mib", "sum_of_margins"])
        for size in (1, 32):
            batches = []
            for j, block in enumerate(s):
                a = [block[16]] if size == 1 else list(block)
                z = [ids[i] for i in a]
                batches.append((pad(z, tok.pad_token_id), torch.tensor([groups[i] for i in a], device="cuda"),
                                sum(map(len, z))))
            for j in [0, 11, 22, 23, 16, 1, 0, 7]:
                for m in models.values():
                    m.forward(*batches[j][:2])
            torch.cuda.synchronize()
            times = {k: [] for k in models}
            meta[str(size)+"_gpu"] = [gpu()]
            for trial in range(6):
                for j in rng.sample(range(24), 24):
                    data, ix, n = batches[j]
                    for pos, name in enumerate(rng.sample(HEADS, len(HEADS))):
                        torch.cuda.synchronize()
                        resident = torch.cuda.memory_allocated()
                        torch.cuda.reset_peak_memory_stats()
                        t0 = time.perf_counter_ns()
                        out = models[name].forward(data, ix)
                        torch.cuda.synchronize()
                        elapsed = (time.perf_counter_ns()-t0)*1e-6
                        extra = (torch.cuda.max_memory_allocated()-resident)/2**20
                        assert torch.isfinite(out).all()
                        times[name].append(elapsed)
                        writer.writerow([size, trial, j, name, pos, int(data["input_ids"].shape[1]),
                                         n, elapsed, extra, float(out.sum())])
                        del out
                meta[str(size)+"_gpu"].append(gpu())
                f.flush()
            for name, values in times.items():
                v = dict(batch=size, model=name, calls=len(values), mean_ms=np.mean(values),
                         p50_ms=np.median(values), p95_ms=np.percentile(values, 95),
                         pairs_per_second=1000*size/np.mean(values),
                         speedup=np.mean(times["ordered28"])/np.mean(values))
                summary.append(v)
                print(v, flush=True)
    meta["timing"] = summary
    meta["raw_sha256"] = fingerprint("out/latency.csv")
    Path("out/latency.json").write_text(json.dumps(meta, sort_keys=True, indent=2))


if __name__ == "__main__":
    latency()
