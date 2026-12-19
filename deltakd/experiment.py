"""DeltaKD pilot. One self-contained entry point for a managed Colab runtime.

Keep a four-prompt intervention intact within a batch. Score the two possible
next tokens in a single forward pass, with no reference answers in the prompt.
"""
import argparse
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import time
from datetime import datetime, timezone

import psutil
import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

STUDENT = "Qwen/Qwen3-0.6B"
TEACHER = "Qwen/Qwen3-1.7B"
REV = {
    TEACHER: "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
    STUDENT: "c1899de289a04d12100db370d81485cdf75e47ca",
}
ROBUST = ("plain", "mirror", "consistency", "bridge", "permuted")
METHODS = ("teacher", "base", "sft", "delta", "features", "distances", "labels",
           "soft", "shuffled", "worst", "focused") + ROBUST
ORDER = [("linked", "keep"), ("linked", "move"), ("fixed", "keep"), ("fixed", "move")]


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False, default=str), encoding="utf8")


def append(path, data):
    with path.open("a", encoding="utf8") as f:
        f.write(json.dumps(data, allow_nan=False) + "\n")


def fingerprint(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def elapsed(start):
    torch.cuda.synchronize()
    return time.perf_counter() - start


def heartbeat(args, phase, step=0, total=0, loss=None):
    mem = psutil.virtual_memory()
    gpus = []
    try:
        status = subprocess.check_output([
            "nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total",
            "--format=csv,noheader,nounits"], text=True, timeout=4)
        for line in status.splitlines():
            name, pct, used, capacity = [part.strip() for part in line.split(",")]
            gpus.append(dict(name=name, util_pct=int(pct), used_mib=int(used), total_mib=int(capacity)))
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    data = dict(name=args.session, phase=phase, method=args.method, step=step,
                total=total, loss=loss, status="idle" if phase == "finished" else "running",
                sampled_at=datetime.now(timezone.utc).isoformat(), gpus=gpus,
                cpu_pct=psutil.cpu_percent(interval=0.1),
                ram_used_gib=round(mem.used / 2**30, 2), ram_total_gib=round(mem.total / 2**30, 2))
    append(args.output / "telemetry.jsonl", data)
    print("DKMETRIC " + json.dumps(data), flush=True)


def quartets(rows):
    if len(rows) % 4:
        raise ValueError("Incomplete intervention")
    for i in range(0, len(rows), 4):
        block = rows[i:i + 4]
        if len({(r["group"], r["field"]) for r in block}) != 1 or [
                (r["rule"], r["action"]) for r in block] != ORDER:
            raise ValueError("Corrupt or reordered intervention")
        yield list(range(i, i + 4))


def distances(h):
    """Return [group-field, 2] cosine distances. Always reduce in FP32."""
    pairs = F.normalize(h.float(), dim=-1).reshape(-1, 2, 2, h.shape[-1])
    return 1 - (pairs[:, :, 0] * pairs[:, :, 1]).sum(-1)


def gap(ds):
    return ds[:, 0] - ds[:, 1]


def relative_effect(h):
    """Rule interaction relative to edit energy, one scalar per quartet.

    Compute both differences in each model's own space. A perfectly constant
    representation has zero effect, with a finite gradient at the origin.
    """
    unit = F.normalize(h.float(), dim=-1).reshape(-1, 2, 2, h.shape[-1])
    shifts = unit[:, :, 1] - unit[:, :, 0]
    numerator = torch.linalg.vector_norm(shifts[:, 0] - shifts[:, 1], dim=-1)
    return numerator / (shifts.square().sum(dim=(1, 2)) + 1e-8).sqrt()


def aligned_js(scores):
    """Compare semantically identical choices after undoing the second swap."""
    pairs = scores.float().reshape(-1, 2, 4, 2)
    first = F.log_softmax(pairs[:, 0] / 2, dim=-1)
    second = F.log_softmax(pairs[:, 1].flip(-1) / 2, dim=-1)
    center = torch.logaddexp(first, second) - math.log(2)
    # Symmetric Jensen-Shannon divergence with temperature squared (T=2).
    terms = first.exp() * (first - center) + second.exp() * (second - center)
    return 2 * terms.sum(-1).mean()


def paired_blocks(rows, mirror):
    quart = list(quartets(rows))
    if len(quart) % 2:
        raise ValueError("Unmatched quartet")
    for left, right in zip(quart[::2], quart[1::2]):
        for i, j in zip(left, right):
            a, b = rows[i], rows[j]
            if (a["family"] == b["family"] or
                    any(a[k] != b[k] for k in ("pair_id", "field", "action", "rule", "original",
                                                "changed", "offset_minutes")) or
                    a["options"] != (b["options"][::-1] if mirror else b["options"]) or
                    (a["gold"] != b["gold"]) != mirror):
                raise ValueError("Incorrectly matched training views")
        yield left + right


def shuffle_pairs(rows, blocks, seed):
    strata = {}
    for i, block in enumerate(blocks):
        a, b = rows[block[0]], rows[block[4]]
        key = a["field"], a["family"], b["family"], a["options"].index(a["original"])
        strata.setdefault(key, []).append(i)
    permutation = list(range(len(blocks)))
    rng = random.Random(seed)
    for members in strata.values():
        if len(members) < 2:
            raise ValueError("Cannot shuffle singleton paired stratum")
        rng.shuffle(members)
        for a, b in zip(members, members[1:] + members[:1]):
            permutation[a] = b
    return permutation


def encode(tokenizer, rows):
    messages = [[{"role": "user", "content": r["prompt"]}] for r in rows]
    texts = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    encodings = tokenizer(texts, add_special_tokens=False, padding=False)["input_ids"]
    if not encodings or max(map(len, encodings)) > 1024:
        raise ValueError("Refusing empty data or truncated prompts")
    return encodings


def forward(model, tokenizer, examples, letter_ids, layer):
    inputs = tokenizer.pad({"input_ids": examples}, padding=True, pad_to_multiple_of=8,
                           return_tensors="pt").to("cuda")
    mask = inputs.attention_mask
    positions = (mask.cumsum(-1) - 1).clamp_min(0)
    with torch.autocast("cuda", dtype=torch.float16):
        out = model(input_ids=inputs.input_ids, attention_mask=mask, position_ids=positions,
                    use_cache=False, output_hidden_states=True, logits_to_keep=1)
    scores = out.logits[:, -1, :].index_select(1, letter_ids).float()
    # Slice and copy so that caching a token never pins the complete hidden sequence.
    h = out.hidden_states[layer][:, -1].float().contiguous()
    return scores, h


@torch.no_grad()
def evaluate(args, model, tokenizer, letter_ids, rows, encoded, capture=False):
    model.eval()
    n = len(rows)
    indices = sorted(range(n), key=lambda i: len(encoded[i]))
    scores, vectors = torch.empty(n, 2), None
    start = last = time.perf_counter()
    for i in range(0, n, args.eval_batch):
        idx = indices[i:i + args.eval_batch]
        logits, h = forward(model, tokenizer, [encoded[j] for j in idx], letter_ids, args.layer)
        scores[idx] = logits.cpu()
        if capture:
            if vectors is None:
                vectors = torch.empty(n, h.shape[1])
            vectors[idx] = h.cpu()
        if time.perf_counter() - last > 12:
            heartbeat(args, "teacher extraction" if capture else "evaluating", i + len(idx), n)
            last = time.perf_counter()
    seconds = elapsed(start)
    if not torch.isfinite(scores).all():
        raise FloatingPointError("Non-finite candidate logits")
    p = scores.softmax(-1)
    predicted = scores.argmax(-1).tolist()
    with (args.output / "predictions.jsonl").open("a", encoding="utf8") as out:
        for i, row in enumerate(rows):
            result = dict(row, method=args.method, seed=args.seed, pred="AB"[predicted[i]],
                          p_a=p[i, 0].item(), logits=scores[i].tolist(), tokens=len(encoded[i]))
            out.write(json.dumps(result, allow_nan=False) + "\n")
    return scores, vectors, seconds


def cache_teacher(args, train, vectors, scores):
    if not torch.isfinite(vectors).all():
        raise FloatingPointError("Non-finite teacher states")
    ds = distances(vectors)
    ratios = relative_effect(vectors)
    payload = {"hash": fingerprint(train), "revision": REV[TEACHER], "layer": args.layer,
               "features": vectors, "distances": ds, "logits": scores, "relative": ratios}
    torch.save(payload, args.output / "teacher.pt")
    torch.save(payload, args.cache / f"teacher-{args.layer}.pt")
    for i, idx in enumerate(quartets(train)):
        first = train[idx[0]]
        append(args.output / "signals.jsonl",
               dict(group=first["group"], field=first["field"], linked=ds[i, 0].item(),
                    fixed=ds[i, 1].item(), delta=gap(ds)[i].item(),
                    relative=ratios[i].item()))


def load_teacher(args, rows):
    data = torch.load(args.cache / f"teacher-{args.layer}.pt", map_location="cpu", weights_only=True)
    if (data["hash"], data["revision"], data["layer"]) != (
            fingerprint(rows), REV[TEACHER], args.layer):
        raise ValueError("Wrong teacher checkpoint, training split, or layer")
    return data


def auxiliary(method, h, scores, ids, blocks, target, projection, scale):
    """Compute one extra objective. Hard-label CE stays identical across arms."""
    if method in ("sft", "worst"):
        return h.new_zeros(())
    if method == "soft":
        t = target["logits"][ids].cuda()
        return F.kl_div(scores.log_softmax(-1), t.softmax(-1), reduction="batchmean")
    if method == "features":
        reference = target["features"][ids].cuda()
        return 1 - F.cosine_similarity(projection(h), reference).mean()
    if method == "labels":
        return F.binary_cross_entropy_with_logits(
            projection(h).flatten(), target["changed"][ids].cuda())
    teacher = target["distances"][blocks].cuda()
    student = distances(h)
    if method in ("delta", "shuffled", "focused"):
        return F.mse_loss(gap(student) / scale, gap(teacher) / scale)
    if method == "distances":
        return F.mse_loss(student / scale, teacher / scale)
    raise ValueError(method)


def train_model(args, base, tokenizer, letters, rows, record):
    from peft import LoraConfig, get_peft_model

    method = args.method
    if method == "labels":
        target = {"changed": torch.tensor([float(r["changed"]) for r in rows])}
    elif method in ("sft", "worst", "plain", "mirror", "consistency"):
        target = {}
    else:
        target = load_teacher(args, rows)
    cfg = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"],
                     lora_dropout=0.0, bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(base, cfg)
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    projection = None
    if method in ("labels", "features"):
        outputs = 1 if method == "labels" else target["features"].shape[1]
        projection = torch.nn.Linear(base.config.hidden_size, outputs, device="cuda")
        trainable.extend(projection.parameters())
    # Set scale entirely on training signals. Never fit a normalizer to held-out prompts.
    scale = 1.0
    if method == "shuffled":
        # A no-fixed-point control preserves field and wording distributions.
        index = {}
        for j, row in enumerate(rows[::4]):
            index.setdefault((row["field"], row["family"]), []).append(j)
        perm = list(range(len(rows) // 4))
        control = random.Random(args.seed)
        for values in index.values():
            if len(values) < 2:
                raise ValueError("Cannot permute a singleton stratum")
            control.shuffle(values)
            for a, b in zip(values, values[1:] + values[:1]):
                perm[a] = b
        target["distances"] = target["distances"][perm]
        dump(args.output / "permutation.json", perm)
    if method in ("delta", "distances", "shuffled", "focused"):
        ds = target["distances"]
        # Normalize the target actually matched by the auxiliary loss.
        # Shuffling rows or reweighting answers must not weaken the gap penalty.
        x = ds if method == "distances" else gap(ds)
        scale = max(0.01, x.square().mean().sqrt().item())
    if method in ROBUST:
        if args.quartets % 2:
            raise ValueError("Use an even number of quartets for paired training")
        chunks = list(paired_blocks(rows, method != "plain"))
        if method in ("bridge", "permuted"):
            # Match both student views to the same, training-only teacher mean.
            means = target["relative"].reshape(-1, 2).mean(-1)
            scale = max(0.1, means.std(unbiased=False).item())
            if method == "permuted":
                perm = shuffle_pairs(rows, chunks, args.seed)
                dump(args.output / "permutation.json", perm)
                means = means[perm]
            means = means.cuda()
    else:
        chunks = list(quartets(rows))
    record["normalizer"] = scale
    record["params_trained"] = sum(p.numel() for p in trainable)
    optim = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", init_scale=256)
    encoded = encode(tokenizer, rows)
    per_step = args.quartets // 2 if method in ROBUST else args.quartets
    total = args.epochs * math.ceil(len(chunks) / per_step)
    rng = random.Random(args.seed)
    start = last = time.perf_counter()
    steps = skipped = 0
    heartbeat(args, "training", 0, total)
    for epoch in range(args.epochs):
        order = list(range(len(chunks)))
        rng.shuffle(order)
        for i in range(0, len(order), per_step):
            block_ids = order[i:i + per_step]
            ids = [j for b in block_ids for j in chunks[b]]
            optim.zero_grad(set_to_none=True)
            logits, h = forward(model, tokenizer, [encoded[j] for j in ids], letters, args.layer)
            labels = torch.tensor(["AB".index(rows[j]["gold"]) for j in ids], device="cuda")
            if method in ("worst", "focused"):
                # One wrong branch fails the quartet. Test this intervention both
                # with and without the teacher so the two effects stay separable.
                individual = F.cross_entropy(logits, labels, reduction="none").view(-1, 4)
                answer = 0.75 * individual.mean() + 0.25 * individual.max(dim=1).values.mean()
            else:
                answer = F.cross_entropy(logits, labels)
            components = {}
            if method in ROBUST:
                js = kd = h.new_zeros(())
                if method in ("consistency", "bridge", "permuted"):
                    js = aligned_js(logits)
                if method in ("bridge", "permuted"):
                    expected = means[block_ids].repeat_interleave(2)
                    kd = F.smooth_l1_loss(relative_effect(h) / scale, expected / scale)
                extra = 10 * js + kd
                components = dict(aligned_js=js.item(), relative_loss=kd.item())
            else:
                extra = auxiliary(method, h, logits, ids, block_ids, target, projection, scale)
            loss = answer + args.weight * extra
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at step {steps}")
            scaler.scale(loss).backward()
            scaler.unscale_(optim)
            norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            previous_scale = scaler.get_scale()
            scaler.step(optim)
            scaler.update()
            skipped_step = scaler.get_scale() < previous_scale
            skipped += int(skipped_step)
            steps += 1
            plain_ce = individual.mean() if method in ("worst", "focused") else answer
            append(args.output / "steps.jsonl",
                   dict(step=steps, epoch=epoch + 1, ids=ids, loss=loss.item(), mean_ce=plain_ce.item(),
                        ce=answer.item(), auxiliary=extra.item(), skipped=skipped_step,
                        gradient_norm=norm.item() if torch.isfinite(norm) else None,
                        lr=args.lr, elapsed_s=time.perf_counter() - start, **components))
            if steps == 1 or steps == total or time.perf_counter() - last >= 10:
                heartbeat(args, "training", steps, total, loss.item())
                last = time.perf_counter()
    if not steps or skipped == steps:
        raise RuntimeError("No successful optimizer steps")
    record.update(training_s=elapsed(start), steps=steps, skipped=skipped)
    model.save_pretrained(args.output / "adapter", save_embedding_layers=False)
    if projection is not None:
        torch.save(projection.state_dict(), args.output / "projection.pt")
    return model


def run(args):
    args.output.mkdir(exist_ok=True, parents=True)
    if (args.output / "predictions.jsonl").exists():
        raise FileExistsError("Use a new output directory for every run")
    args.cache.mkdir(exist_ok=True, parents=True)
    if not torch.cuda.is_available():
        raise RuntimeError("Select a GPU runtime")
    if min(args.quartets, args.epochs, args.eval_batch, args.lr) <= 0 or args.weight < 0:
        raise ValueError("Invalid batch, training length or learning parameters")
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    model_id = TEACHER if args.method == "teacher" else STUDENT
    rows = [json.loads(line) for line in args.data.read_text(encoding="utf-8-sig").splitlines()]
    train = [r for r in rows if r["split"] == "train" and r["benchmark"] == "schedule"]
    split_rows = [r for r in rows if r["split"] in args.split and r["split"] != "train"]
    fit = args.method not in ("base", "teacher") and not args.adapter
    if not split_rows or (fit and not train):
        raise ValueError("No rows for requested evaluation or training")
    if train:
        list(quartets(train))
    if (fit or train) and any(r["split"] == "test" or r["benchmark"] == "copa" for r in rows):
        raise ValueError("Keep the evaluation file separate from training")
    if args.adapter and args.method in ("teacher", "base"):
        raise ValueError("Adapters are for trained students only")
    env = {k: importlib.metadata.version(k) for k in (
        "torch", "peft", "transformers", "accelerate", "huggingface-hub", "psutil")}
    record = dict(config=vars(args), model=model_id, revision=REV[model_id], packages=env,
                  python=sys.version, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                  hash=fingerprint(rows), train_rows=len(train), eval_rows=len(split_rows))
    dump(args.output / "manifest.json", record)
    start = time.perf_counter()
    heartbeat(args, "loading")
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=REV[model_id], padding_side="left")
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    ids = [tokenizer.encode(ch, add_special_tokens=False) for ch in "AB"]
    if any(len(t) != 1 for t in ids):
        raise ValueError("Single-token answer choices required")
    letters = torch.tensor([t[0] for t in ids], device="cuda")
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=REV[model_id], dtype=torch.float16, attn_implementation="sdpa"
    ).to("cuda")
    record["load_s"] = elapsed(start)
    if args.adapter:
        from peft import PeftModel
        record["adapter_sha256"] = hashlib.sha256(
            (args.adapter / "adapter_model.safetensors").read_bytes()).hexdigest()
        model = PeftModel.from_pretrained(model, str(args.adapter), is_trainable=False)
    if train and args.method == "teacher":
        heartbeat(args, "teacher extraction", 0, len(train))
        scores, vectors, duration = evaluate(
            args, model, tokenizer, letters, train, encode(tokenizer, train), True)
        record["teacher_cache_s"] = duration
        cache_teacher(args, train, vectors, scores)
    if fit:
        model = train_model(args, model, tokenizer, letters, train, record)
    heartbeat(args, "evaluating", 0, len(split_rows))
    _, _, record["evaluation_s"] = evaluate(
        args, model, tokenizer, letters, split_rows, encode(tokenizer, split_rows))
    record.update(peak_allocated_mib=round(torch.cuda.max_memory_allocated()/2**20, 1),
                  wall_s=elapsed(start), completed=True)
    dump(args.output / "manifest.json", record)
    heartbeat(args, "finished", len(split_rows), len(split_rows))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--session", default="deltakd-pilot")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--method", choices=METHODS)
    mode.add_argument("--train-suite", nargs="+", choices=METHODS[2:])
    mode.add_argument("--evaluate", nargs="+", metavar="FROZEN_RUN")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--seeds", nargs="+", type=int, help="Run each training arm for these seeds")
    p.add_argument("--layer", type=int, default=21)
    p.add_argument("--split", nargs="+", default=["validation", "test"])
    p.add_argument("--eval-batch", type=int, default=24)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=0.00015)
    p.add_argument("--weight", type=float, default=0.1)
    p.add_argument("--quartets", type=int, default=3)
    return p.parse_args()


def suite(args):
    """Run independent arms sequentially, or score previously frozen adapters.

    Each subdirectory contains its own complete provenance. Inference never
    reloads teacher targets. Weight files are identified by digest and parent.
    """
    import gc
    import re

    if args.seeds and not args.train_suite:
        raise ValueError("--seeds requires --train-suite")
    if args.method:
        return run(args)
    if args.adapter:
        raise ValueError("Supply adapter names through --evaluate instead")
    plan = []
    if args.evaluate:
        for name in args.evaluate:
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}(?:/[A-Za-z0-9][A-Za-z0-9_-]{0,63})?", name):
                raise ValueError("Expected a run name")
            parent = args.output.parent / name
            meta = json.loads((parent / "manifest.json").read_text())
            cfg = meta["config"]
            if not meta.get("completed") or cfg.get("adapter"):
                raise ValueError(f"Invalid source for {name}")
            adapter = None if cfg["method"] in ("base", "teacher") else parent / "adapter"
            if adapter and not (adapter / "adapter_model.safetensors").is_file():
                raise ValueError(f"Missing trained adapter: {name}")
            plan.append((name.replace("/", "_"), cfg["method"], cfg["seed"], adapter))
    else:
        for seed in args.seeds or [args.seed]:
            for method in args.train_suite:
                name = f"{method}_{seed}" if args.seeds else method
                plan.append((name, method, seed, None))
    if len({m[0] for m in plan}) != len(plan):
        raise ValueError("Repeated run in suite")
    for name, method, seed, adapter in plan:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        run(argparse.Namespace(**{**vars(args), "output": args.output / name,
                                  "method": method, "adapter": adapter, "seed": seed}))


if __name__ == "__main__":
    suite(parse_args())
