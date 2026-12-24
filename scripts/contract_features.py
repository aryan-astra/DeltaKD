"""Run frozen Qwen extraction and paired feature distillation exclusively on a CUDA host."""

import gc
import json
import sys
import time

from deltakd.contract_data import OUTPUT, definitions, read, sha
from scripts import readout


def prompt(r, descriptions):
    return (f"Clause type: {r['family']}\nDefinition: {descriptions[r['family']]}\n"
            f"Contract excerpt:\n{r['text']}\n"
            "Does this excerpt express the specified clause? Answer Yes or No only.")


def capture(split, role):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from safetensors.torch import save_file

    source = OUTPUT / (split + ".jsonl")
    stem = OUTPUT / f"{split}_{role}"
    dest = stem.with_suffix(".safetensors")
    spec = {"student": readout.STUDENT, "teacher": readout.TEACHER}[role]
    name, revision = spec
    if dest.exists():
        record = json.loads(stem.with_suffix(".json").read_bytes())
        if (record["input"] != sha(source) or record["features"] != sha(dest)
                or record["revision"] != revision or record["script"] != sha_script()):
            raise ValueError("Changed cached extraction")
        return
    start = time.perf_counter()
    data = read(source)
    torch.cuda.reset_peak_memory_stats()
    tok = AutoTokenizer.from_pretrained(name, revision=revision, local_files_only=True)
    tok.padding_side = "left"
    desc = definitions()
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    texts = tok.apply_chat_template(
        [[dict(role="user", content=prompt(x, desc))] for x in data],
        tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids = tok(texts, add_special_tokens=False)["input_ids"]
    if max(map(len, ids)) > 1024:
        raise ValueError("Prompt exceeds the declared context")
    labels = [tok.encode(v, add_special_tokens=False) for v in ("Yes", "No")]
    if not all(len(x) == 1 for x in labels) or labels[0] == labels[1]:
        raise ValueError("Unexpected output tokenizer")
    model = AutoModelForCausalLM.from_pretrained(
        name, revision=revision, local_files_only=True, dtype=torch.float16,
        attn_implementation="sdpa").cuda().eval()
    indices = torch.tensor([x[0] for x in labels], device="cuda")
    h = torch.empty(len(data), model.config.hidden_size)
    margin = torch.empty(len(data))
    order = sorted(range(len(data)), key=lambda i: len(ids[i]))
    torch.cuda.synchronize()
    ready = time.perf_counter()
    total = 0
    with torch.inference_mode():
        i = 0
        while i < len(order):
            batch = order[i:i+48]
            while len(batch) * len(ids[batch[-1]]) > 5200:
                batch.pop()
            enc = tok.pad({"input_ids": [ids[j] for j in batch]}, padding=True,
                          pad_to_multiple_of=8, return_tensors="pt").to("cuda")
            att = enc.attention_mask
            pos = (att.cumsum(-1) - 1).clamp_min(0)
            out = model(input_ids=enc.input_ids, attention_mask=att, position_ids=pos,
                        output_hidden_states=True, use_cache=False, logits_to_keep=1)
            h[batch] = out.hidden_states[readout.LAYER][:, -1].float().cpu()
            logits = out.logits[:, -1].index_select(1, indices).float()
            margin[batch] = (logits[:, 0] - logits[:, 1]).cpu()
            total += enc.input_ids.numel()
            del out
            if i // 400 != (i + len(batch)) // 400 or not i:
                print(split, role, i + len(batch), "/", len(data), round(time.perf_counter()-ready, 1))
            i += len(batch)
    if not torch.isfinite(h).all() or not torch.isfinite(margin).all():
        raise ValueError("Nonfinite representation")
    result = dict(input=sha(source), script=sha_script(), rows=len(data), model=name,
                  revision=revision, layer=readout.LAYER, labels=labels,
                  tokens=list(map(len, ids)), padded_tokens=total,
                  peak_mib=torch.cuda.max_memory_allocated()/2**20,
                  load_s=ready-start, inference_s=time.perf_counter()-ready)
    save_file({"hidden": h, "margin": margin}, dest)
    readout.write(stem.with_suffix(".json"), dict(result, features=sha(dest)))


def sha_script():
    from pathlib import Path
    return sha(Path(__file__))


def fit():
    from safetensors.torch import load_file

    data = read(OUTPUT / "train.jsonl")
    if any(not p["linked"] or n["linked"] or p["family"] != n["family"]
           for p, n in zip(data[::2], data[1::2], strict=True)):
        raise ValueError("Expected positive, hard negative pairs within a clause type")
    s, t = [load_file(OUTPUT / f"train_{m}.safetensors")["hidden"] for m in ("student", "teacher")]
    # A random cycle over individual pairs. Clause frequencies are unequal.
    targets = [dict(linked=r["linked"], family=i//2) for i, r in enumerate(data)]
    info = readout.train(s, t, targets, OUTPUT)
    readout.write(OUTPUT / "fit.json", info)


def main(split):
    import torch
    from safetensors.torch import load_file

    if split not in ("train", "dev", "test") or not torch.cuda.is_available():
        raise ValueError("Choose train, dev or test on a CUDA machine")
    torch.set_num_threads(2)
    for role in ("student", "teacher"):
        capture(split, role)
        gc.collect()
        torch.cuda.empty_cache()
    if split == "train":
        fit()
    data = read(OUTPUT / f"{split}.jsonl")
    s, t = [load_file(OUTPUT / f"{split}_{m}.safetensors") for m in ("student", "teacher")]
    scores = dict(student=s["margin"].tolist(), teacher=t["margin"].tolist())
    readout.score(data, s["hidden"], OUTPUT, scores)
    readout.write(OUTPUT / f"{split}_scores.json", scores)
    print("Finished", split)


if __name__ == "__main__":
    main(sys.argv[1])
