"""Independent frozen-teacher format check on validation review questions only.

Run with --data mirrored.jsonl --output probe.jsonl on the cached Colab GPU.
Options are indexed by A/B, independent of display order. The choice# condition
changes both displayed labels and the assistant prefill. The final cue is fixed.
"""

import argparse
import hashlib
import json
import random
import sys
import time
from itertools import product
from pathlib import Path

MODEL = "Qwen/Qwen3-1.7B"
REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
DATA_SHA256 = "65c78eed64c81f9b670f03612cc55aaf44ff22bfad6edcb03de344caade7a088"
SEED, BATCH = 42, 40
CUE = "Which is correct? Answer A or B only."
SUFFIX = "<|im_start|>assistant\n<think>\n\n</think>\n\n"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def validation(path):
    data = path.read_bytes()
    if sha(data) != DATA_SHA256:
        raise ValueError("Expected the pinned mirrored development file")
    rows = [r for r in map(json.loads, data.splitlines())
            if r["split"] == "validation" and r["benchmark"] == "schedule"
            and r["field"] == "review"]
    if len(rows) != 128 or len({r["id"] for r in rows}) != 128:
        raise ValueError("Expected 128 unique validation review questions")
    return rows


def variants(row):
    """Cross the tag of the original time, the first displayed tag and the format."""
    a, b = row["options"]
    tail = f"\nA) {a}\nB) {b}\n{CUE}"
    old = row["original"]
    moved = row["rule"] == "linked" and row["action"] == "move"
    if (not row["prompt"].endswith(tail) or a == b or old not in (a, b)
            or row["changed"] != moved or row["gold"] not in ("A", "B")
            or ((a if row["gold"] == "A" else b) != old) != moved):
        raise ValueError(f"Invalid review choice for {row['id']}")
    new = b if old == a else a
    stem = row["prompt"].removesuffix(tail)
    for original, first, prefix in product("AB", "AB", ("", "choice#")):
        options = [old, new] if original == "A" else [new, old]
        order = "AB" if first == "A" else "BA"
        lines = "".join(f"\n{prefix}{k}) {options['AB'.index(k)]}" for k in order)
        yield dict(row, source_id=row["id"], source_sha256=sha(row["prompt"].encode()),
                   condition_id=f"{row['id']}:{original}:{first}:{prefix or 'bare'}",
                   original_label=original, first_label=first, prefix=prefix,
                   prompt=f"{stem}{lines}\n{CUE}", options=options,
                   gold="AB"[options.index(new if moved else old)])


def letter_ids(tokenizer):
    ids = [tokenizer.encode(c, add_special_tokens=False) for c in "AB"]
    if any(len(x) != 1 for x in ids) or ids[0] == ids[1]:
        raise ValueError("Expected two distinct single-token letters")
    return [x[0] for x in ids]


def encode(tokenizer, row, letters):
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": row["prompt"]}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False)
    if not text.endswith(SUFFIX):
        raise ValueError("Unexpected Qwen3 non-thinking assistant boundary")
    text += row["prefix"]
    ids = tokenizer.encode(text, add_special_tokens=False)
    if not 0 < len(ids) <= 1024:
        raise ValueError("Empty or overlong prompt")
    # A tokenizer may merge '#A' when encoding a complete string. A causal
    # continuation cannot re-tokenize an already supplied assistant prefix.
    joint = {}
    for letter, token in zip("AB", letters, strict=True):
        continuation = ids + [token]
        if tokenizer.decode(continuation, skip_special_tokens=False,
                            clean_up_tokenization_spaces=False) != text + letter:
            raise ValueError("Candidate does not decode as the requested continuation")
        joint[letter] = tokenizer.encode(text + letter, add_special_tokens=False) == continuation
    row.update(tokens=len(ids), prompt_sha256=sha(text.encode()),
               input_sha256=sha(json.dumps(ids, separators=(",", ":")).encode()),
               joint_tokenization_matches=joint)
    return ids


def predict(torch, model, tokenizer, rows, encoded, letters):
    candidates = torch.tensor(letters, device="cuda")
    indices = sorted(range(len(rows)), key=lambda i: len(encoded[i]))
    with torch.inference_mode():
        for start in range(0, len(rows), BATCH):
            batch = indices[start:start + BATCH]
            inputs = tokenizer.pad({"input_ids": [encoded[j] for j in batch]}, padding=True,
                                   pad_to_multiple_of=8, return_tensors="pt").to("cuda")
            mask = inputs.attention_mask
            positions = (mask.cumsum(-1) - 1).clamp_min(0)
            with torch.autocast("cuda", dtype=torch.float16):
                out = model(input_ids=inputs.input_ids, attention_mask=mask,
                            position_ids=positions, use_cache=False, logits_to_keep=1)
            full = out.logits[:, -1, :].float()
            logits = full.index_select(1, candidates)
            mass = full.softmax(-1).index_select(1, candidates).sum(-1)
            p_a = logits.softmax(-1)[:, 0]
            for j, scores, prob, ab in zip(batch, logits.tolist(), p_a.tolist(),
                                           mass.tolist(), strict=True):
                row = rows[j]
                index = int(scores[1] > scores[0])  # Ties go to A, as in the main study.
                pred = "AB"[index]
                row.update(method="teacher", seed=SEED, pred=pred, correct=pred == row["gold"],
                           selected_value=row["options"][index], logits=scores, p_a=prob,
                           ab_mass=ab)


def run(data, output):
    start = time.perf_counter()
    meta_path = output.with_suffix(".meta.json")
    if output.exists() or meta_path.exists():
        raise FileExistsError("Use a new prediction and metadata path")
    source = validation(data)
    rows = [v for row in source for v in variants(row)]
    import torch
    import transformers

    if not torch.cuda.is_available():
        raise RuntimeError("Expected a GPU runtime with the pinned teacher already cached")
    torch.manual_seed(SEED)
    random.seed(SEED)
    torch.cuda.reset_peak_memory_stats()
    loading = time.perf_counter()
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        MODEL, revision=REVISION, local_files_only=True, padding_side="left")
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    letters = letter_ids(tokenizer)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, local_files_only=True, dtype=torch.float16,
        attn_implementation="sdpa").to("cuda").eval()
    model.requires_grad_(False)
    torch.cuda.synchronize()
    encoding = time.perf_counter()
    encoded = [encode(tokenizer, row, letters) for row in rows]
    inference = time.perf_counter()
    predict(torch, model, tokenizer, rows, encoded, letters)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - inference
    payload = "".join(json.dumps(r, sort_keys=True, allow_nan=False) + "\n" for r in rows).encode()
    meta = dict(
        completed=True, model=MODEL, revision=REVISION, seed=SEED, eval_batch=BATCH,
        split="validation", field="review", source_rows=len(source), eval_rows=len(rows),
        data_sha256=DATA_SHA256, predictions_sha256=sha(payload),
        script_sha256=sha(Path(__file__).read_bytes()), python=sys.version,
        packages=dict(torch=torch.__version__, transformers=transformers.__version__),
        cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(), dtype="float16",
        attention="sdpa", enable_thinking=False, padding_side=tokenizer.padding_side,
        pad_token_id=tokenizer.pad_token_id, letter_ids=dict(zip("AB", letters)),
        assistant_suffix=SUFFIX, cue=CUE, min_tokens=min(map(len, encoded)),
        max_tokens=max(map(len, encoded)), total_tokens=sum(map(len, encoded)),
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        load_s=encoding - loading, encode_s=inference - encoding, evaluation_s=elapsed,
        wall_s=time.perf_counter() - start)
    with output.open("xb") as f:
        f.write(payload)
    with meta_path.open("x", encoding="utf8") as f:
        json.dump(meta, f, indent=2, allow_nan=False)
    print(json.dumps(meta))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.output)
