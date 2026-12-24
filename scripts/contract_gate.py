"""Time a bounded residual and its exact skip rule on the same warm T4."""

import json
import sys
import time
from pathlib import Path

import numpy as np

from deltakd.contract_data import OUTPUT, definitions, read, sha
from deltakd.contract_grade import LOCK, standardize
from deltakd.contract_residual import FREEZE, NAMES, WEIGHTS, hashes
from scripts.contract_features import prompt
from scripts.readout import LAYER, STUDENT

LIMIT = 2.0
TARGETS = ("rank_teacher", "rank_labels")
DEST = OUTPUT / "gate"


def active(lex, cfg):
    """Even a maximal correction cannot cross the threshold outside this interval."""
    score = (1 - cfg["weight"]) * standardize(lex, cfg["lex"])
    return np.abs(score - cfg["threshold"]) <= cfg["weight"] * LIMIT + 1e-12


def decide(lex, residual, cfg):
    raw = (1 - cfg["weight"]) * standardize(lex, cfg["lex"])
    correction = np.clip(standardize(residual, cfg["head"]), -LIMIT, LIMIT)
    return raw + cfg["weight"] * correction >= cfg["threshold"]


def run():
    import torch
    from safetensors.numpy import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("Use a Colab GPU")
    meta = json.loads(FREEZE.read_bytes())
    if hashes() != meta["files"]:
        raise ValueError("Changed head or lock")
    DEST.mkdir()
    torch.set_num_threads(2)
    name, rev = STUDENT
    tokenizer = AutoTokenizer.from_pretrained(name, revision=rev, local_files_only=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, revision=rev, local_files_only=True,
            dtype=torch.float16, attn_implementation="sdpa").cuda().eval()
    weights = load_file(WEIGHTS)["weights"]
    data = read(OUTPUT / "test.jsonl")
    descriptions = definitions()
    lex = np.array([r["margin"] for r in data])
    configs = [meta["config"][m] for m in TARGETS]
    mask = active(lex, configs[0])
    if not all(np.array_equal(mask, active(lex, p)) for p in configs):
        raise ValueError("The timing comparison requires identical active sets")
    indices = np.flatnonzero(mask)
    print("Selected", len(indices), "of", len(data))
    metadata = dict(device=torch.cuda.get_device_name(), limit=LIMIT, script=sha(Path(__file__)),
                    head=sha(WEIGHTS), lock=sha(LOCK), mode_lock=sha(FREEZE),
                    items=len(data), selected=indices.tolist(), passes=[])

    @torch.inference_mode()
    def predict(subset):
        # Include prompt preparation, encoding, CPU copy and both linear heads.
        torch.cuda.synchronize()
        start = time.perf_counter()
        texts = tokenizer.apply_chat_template(
            [[dict(role="user", content=prompt(data[j], descriptions))] for j in subset],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = tokenizer(texts, add_special_tokens=False)["input_ids"]
        order = sorted(range(len(subset)), key=lambda k: len(ids[k]))
        if max(map(len, ids)) > 1024:
            raise ValueError("Long prompt")
        pred = np.empty((len(subset), len(NAMES)))
        padded = 0
        i = 0
        while i < len(order):
            batch = order[i:i+48]
            while len(batch) * len(ids[batch[-1]]) > 5200:
                batch.pop()
            enc = tokenizer.pad({"input_ids": [ids[j] for j in batch]}, padding=True,
                                pad_to_multiple_of=8, return_tensors="pt").to("cuda")
            att = enc.attention_mask
            pos = (att.cumsum(-1) - 1).clamp_min(0)
            out = model(input_ids=enc.input_ids, attention_mask=att, position_ids=pos,
                        output_hidden_states=True, use_cache=False, logits_to_keep=1)
            h = out.hidden_states[LAYER][:, -1].double().cpu().numpy()
            pred[batch] = (h / np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-8)) @ weights
            padded += enc.input_ids.numel()
            i += len(batch)
            del out
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        if not np.isfinite(pred).all():
            raise ValueError("Nonfinite outputs")
        return pred, dict(elapsed_s=seconds, candidates=len(subset), padded_tokens=padded,
                          tokens=sum(map(len, ids)), peak_mib=torch.cuda.max_memory_allocated()/2**20)

    total = np.arange(len(data))
    predict(total[:96])
    for j, mode in enumerate(("full", "gated", "gated", "full")):
        subset = total if mode == "full" else indices
        torch.cuda.reset_peak_memory_stats()
        values, info = predict(subset)
        path = DEST / f"{mode}_{j}.npy"
        np.save(path, values, allow_pickle=False)
        metadata["passes"].append(dict(**info, mode=mode, file=path.name, sha256=sha(path)))
        (DEST / "timings.json").write_text(json.dumps(metadata, indent=2))
        print(j, mode, info, flush=True)


if __name__ == "__main__":
    run()
