"""Self-contained rule readout. Fit and scoring consume physically separate input files."""

import argparse
import gc
import hashlib
import json
import sys
import time
from importlib.metadata import version
from pathlib import Path
from random import Random

STUDENT = ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca")
TEACHER = ("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")
TRAIN = "f90ba1cc594cf37c818e2159b88752bfcacd9a225c47c0a9089cd2fff1b62bce"
QUERIES = "1469f8a3df268f432d8ab123e98de84e40fbd1db4de92836fc652cec17747e04"
SEEDS = (17, 42, 73)
METHODS = ("labels", "matched", "mismatch", "self")
LAYER, BATCH, WIDTH, STEPS = 21, 40, 64, 96


def prompt(rule):
    return ("Read this scheduling rule.\n" + rule +
            "\nIf the meeting starts at a different time, must the review move too? "
            "Answer Yes or No only.")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    with path.open("x", encoding="utf8") as f:
        json.dump(obj, f, indent=2, allow_nan=False)


def append(stream, obj):
    stream.write(json.dumps(obj, allow_nan=False) + "\n")


def inputs(path, stage):
    fitting = stage == "fit"
    if digest(path) != (TRAIN if fitting else QUERIES):
        raise ValueError("Incorrect input for this stage")
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    if len(rows) != (384 if fitting else 1024) or len({x["key"] for x in rows}) != len(rows):
        raise ValueError("Invalid example inventory")
    if fitting:
        for a, b in zip(rows[::2], rows[1::2], strict=True):
            if (not a["linked"] or b["linked"] or a["family"] != b["family"]
                    or a["group"] != b["group"] or a["text"] == b["text"]):
                raise ValueError("Bad training pair")
    elif any(set(r) != {"key", "text"} for r in rows):
        raise ValueError("Scoring must be blind")
    return rows


def derange(families, seed):
    # A random cycle over families, followed by a bijection of examples.
    rng = Random(seed)
    groups = sorted(set(families))
    if len(groups) < 2:
        raise ValueError("Need distinct families")
    rng.shuffle(groups)
    indices = [None] * len(families)
    for src, dst in zip(groups, groups[1:] + groups[:1]):
        left = [j for j, family in enumerate(families) if family == src]
        right = [j for j, family in enumerate(families) if family == dst]
        rng.shuffle(right)
        for a, b in zip(left, right, strict=True):
            indices[a] = b
    return indices


def capture(rows, spec, stage):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    name, revision = spec
    tok = AutoTokenizer.from_pretrained(name, revision=revision, local_files_only=True,
                                       padding_side="left")
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        name, revision=revision, local_files_only=True, dtype=torch.float16,
        attn_implementation="sdpa").to("cuda").eval()
    model.requires_grad_(False)
    ids = [tok.encode(t, add_special_tokens=False) for t in ("Yes", "No")]
    if any(len(x) != 1 for x in ids) or ids[0] == ids[1]:
        raise ValueError("Expected distinct single-token labels")
    output_ids = torch.tensor([x[0] for x in ids], device="cuda")
    messages = [[dict(role="user", content=prompt(r["text"]))] for r in rows]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)
    encoded = tok(text, add_special_tokens=False, padding=False)["input_ids"]
    if max(map(len, encoded)) > 512:
        raise ValueError("Long input")
    order = sorted(range(len(rows)), key=lambda i: len(encoded[i]))
    h = torch.empty(len(rows), model.config.hidden_size)
    logits = torch.empty(len(rows), 2)
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.no_grad():
        for i in range(0, len(order), BATCH):
            idx = order[i:i+BATCH]
            batch = tok.pad({"input_ids": [encoded[j] for j in idx]}, padding=True,
                            pad_to_multiple_of=8, return_tensors="pt").to("cuda")
            mask = batch.attention_mask
            positions = (mask.cumsum(-1) - 1).clamp_min(0)
            out = model(input_ids=batch.input_ids, attention_mask=mask, position_ids=positions,
                        use_cache=False, output_hidden_states=True, logits_to_keep=1)
            h[idx] = out.hidden_states[LAYER][:, -1].float().cpu()
            logits[idx] = out.logits[:, -1].index_select(1, output_ids).float().cpu()
            del out
            if i % (BATCH * 6) == 0:
                print("DKMETRIC " + json.dumps(dict(phase=stage, method=name,
                      step=i+len(idx), total=len(rows), peak_mib=torch.cuda.max_memory_allocated()/2**20)),
                      flush=True)
    if not torch.isfinite(h).all() or not torch.isfinite(logits).all():
        raise ValueError("Nonfinite model outputs")
    timing = dict(name=name, revision=revision, tokens=list(map(len, encoded)),
                  labels=ids, batch=BATCH, layer=LAYER, load_and_tokenize_s=start-t0,
                  inference_s=time.perf_counter()-start,
                  peak_mib=torch.cuda.max_memory_allocated()/2**20)
    return h, logits, timing


def targets(h):
    from torch.nn import functional as F

    unit = F.normalize(h, dim=-1)
    delta = unit[::2] - unit[1::2]
    if (delta.norm(dim=1) < 1e-7).any():
        raise ValueError("Indistinguishable pair")
    return F.normalize(delta, dim=1)


def train(features, teacher, rows, dest):
    import torch
    from torch import nn
    from torch.nn import functional as F
    from safetensors.torch import save_file

    x = F.normalize(features.cuda(), dim=-1)
    center = x.mean(0)
    x = x - center
    scale = x.square().mean().sqrt().clamp_min(1e-6)
    x = x / scale
    y = torch.tensor([int(r["linked"]) for r in rows], device="cuda", dtype=torch.float32)
    t = targets(teacher.cuda())
    own = targets(features.cuda())
    if own.shape[1] > t.shape[1]:
        raise ValueError("Self target wider than teacher")
    own = F.pad(own, (0, t.shape[1]-own.shape[1]))
    families = [r["family"] for r in rows[::2]]
    archive = {"center": center, "scale": scale}
    info = {}
    with (dest / "steps.jsonl").open("x") as stream:
        for seed in SEEDS:
            perm = derange(families, seed)
            for method in METHODS:
                name = f"{method}_{seed}"
                torch.manual_seed(seed)
                body = nn.Sequential(nn.Linear(x.shape[1], WIDTH), nn.GELU()).cuda()
                output = nn.Linear(WIDTH, 1).cuda()
                projection = nn.Linear(WIDTH, t.shape[1], bias=False).cuda()
                params = list(body.parameters()) + list(output.parameters())
                if method != "labels":
                    params.extend(projection.parameters())
                opt = torch.optim.AdamW(params, lr=0.001, weight_decay=0.01)
                reference = {"labels": None, "matched": t, "mismatch": t[perm], "self": own}[method]
                if reference is not None:
                    reference = torch.stack((reference, -reference), dim=1).flatten(0, 1)
                torch.cuda.synchronize()
                start = time.perf_counter()
                for step in range(1, STEPS + 1):
                    opt.zero_grad(set_to_none=True)
                    hidden = body(x)
                    logits = output(hidden).flatten()
                    bce = F.binary_cross_entropy_with_logits(logits, y)
                    alignment = bce.new_zeros(())
                    if reference is not None:
                        alignment = 1 - F.cosine_similarity(projection(hidden), reference).mean()
                    loss = bce + 0.25 * alignment
                    loss.backward()
                    norm = nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True)
                    opt.step()
                    append(stream, dict(method=method, seed=seed, step=step, loss=float(loss.detach()),
                                        bce=float(bce.detach()), alignment=float(alignment.detach()),
                                        grad_norm=float(norm)))
                torch.cuda.synchronize()
                info[name] = dict(training_s=time.perf_counter()-start,
                                  params=sum(p.numel() for p in params),
                                  deployed=sum(p.numel() for p in [*body.parameters(), *output.parameters()]),
                                  permutation=perm if method == "mismatch" else None)
                for key, module in (("body", body[0]), ("output", output), ("projection", projection)):
                    if key == "projection" and method == "labels":
                        continue
                    for k, p in module.named_parameters():
                        archive[f"{name}.{key}.{k}"] = p.detach().cpu()
    save_file({k: v.cpu() for k, v in archive.items()}, dest / "heads.safetensors")
    return info


def score(rows, reps, folder, scores):
    import torch
    from torch.nn import functional as F
    from safetensors.torch import load_file

    state = load_file(folder / "heads.safetensors", device="cpu")
    x = (F.normalize(reps, dim=-1) - state["center"]) / state["scale"]
    for seed in SEEDS:
        for method in METHODS:
            k = f"{method}_{seed}"
            h = F.gelu(F.linear(x, state[k+".body.weight"], state[k+".body.bias"]))
            s = F.linear(h, state[k+".output.weight"], state[k+".output.bias"]).flatten()
            scores[k] = s.tolist()


def run(data, output, stage):
    import torch
    from safetensors.torch import save_file

    torch.set_num_threads(2)
    torch.manual_seed(42)
    rows = inputs(data, stage)
    output.mkdir(parents=True)
    record = dict(stage=stage, input_sha256=digest(data), script_sha256=digest(Path(__file__)),
                  python=sys.version, packages={k: version(k) for k in ("torch", "transformers",
                  "safetensors")}, device=torch.cuda.get_device_name(), rows=len(rows))
    scores, arrays = {}, {}
    for name, spec in (("student", STUDENT), ("teacher", TEACHER)):
        h, logits, record[name] = capture(rows, spec, stage)
        arrays[name], arrays[name+"_logits"] = h, logits
        scores[name] = (logits[:, 0] - logits[:, 1]).tolist()
        gc.collect()
        torch.cuda.empty_cache()
    save_file(arrays, output / "features.safetensors")
    if stage == "fit":
        record["heads"] = train(arrays["student"], arrays["teacher"], rows, output)
        fitted = output
    else:
        fitted = output.parent / "fit_rules"
        meta = json.loads((fitted / "manifest.json").read_text())
        if (meta["input_sha256"] != TRAIN or meta["script_sha256"] != record["script_sha256"]
                or meta["weights_sha256"] != digest(fitted / "heads.safetensors")):
            raise ValueError("Frozen readout changed")
    record["weights_sha256"] = digest(fitted / "heads.safetensors")
    score(rows, arrays["student"], fitted, scores)
    with (output / "predictions.jsonl").open("x") as f:
        for i, row in enumerate(rows):
            append(f, dict(key=row["key"], margins={k: v[i] for k, v in scores.items()}))
    record["features_sha256"] = digest(output / "features.safetensors")
    record["predictions_sha256"] = digest(output / "predictions.jsonl")
    write(output / "manifest.json", record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("stage", choices=["fit", "score"])
    args = parser.parse_args()
    run(args.data, args.output, args.stage)
