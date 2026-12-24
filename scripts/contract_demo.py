"""Extract verbatim clauses with a frozen Qwen student on Colab. No teacher at inference."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np

from deltakd.contract_data import OUTPUT, candidates, definitions, load, sha
from deltakd.contract_grade import LOCK, group_items, reply
from deltakd.contract_residual import FREEZE, NAMES, WEIGHTS
from scripts.contract_features import prompt
from scripts.contract_gate import active, decide
from scripts.readout import LAYER, STUDENT


def fixed_batches(lengths):
    """Give a prompt the same tensor dimensions even when other prompts are dropped."""
    groups = defaultdict(list)
    for i, length in enumerate(lengths):
        if not 0 < length <= 1024:
            raise ValueError("Expected 1 to 1024 tokens")
        groups[32 * ((length+31)//32)].append(i)
    for width, ids in sorted(groups.items()):
        size = min(32, 5120 // width)
        for start in range(0, len(ids), size):
            real = ids[start:start+size]
            yield width, real, real + [real[-1]] * (size - len(real))


class Extractor:
    def __init__(self):
        import joblib
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from safetensors.numpy import load_file

        if not torch.cuda.is_available():
            raise RuntimeError("Use a CUDA runtime")
        torch.set_num_threads(2)
        training = json.loads(LOCK.read_bytes())
        residual = json.loads(FREEZE.read_bytes())
        retrieval = OUTPUT / "retrieval.joblib"
        if (sha(retrieval) != training["files"][retrieval.name] or sha(WEIGHTS) != residual["files"]["weights"]
                or sha(LOCK) != residual["files"]["lock"]):
            raise ValueError("Weights do not match fitted models")
        # Only trust artifacts produced by the local training run in this Colab session.
        self.vectorizer, classifiers = joblib.load(retrieval)
        self.descriptions = definitions()
        self.models = dict(zip(self.descriptions, classifiers, strict=True))
        self.head = load_file(WEIGHTS)["weights"][:, NAMES.index("rank_teacher")]
        self.cfg = residual["config"]["rank_teacher"]
        name, revision = STUDENT
        self.tok = AutoTokenizer.from_pretrained(name, revision=revision, local_files_only=True)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.lm = AutoModelForCausalLM.from_pretrained(
            name, revision=revision, dtype=torch.float16, local_files_only=True,
            attn_implementation="sdpa").cuda().eval()

    def infer(self, rows):
        import torch

        if not rows:
            return np.empty(0), 0
        chats = [[dict(role="user", content=prompt(row, self.descriptions))] for row in rows]
        texts = self.tok.apply_chat_template(chats, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)
        ids = self.tok(texts, add_special_tokens=False)["input_ids"]
        scores = np.empty(len(rows))
        padded = 0
        with torch.inference_mode():
            for width, real, batch in fixed_batches(map(len, ids)):
                inputs = self.tok.pad({"input_ids": [ids[i] for i in batch]},
                                      padding="max_length", max_length=width, return_tensors="pt")
                mask = inputs.attention_mask.cuda()
                pos = (mask.cumsum(-1)-1).clamp_min(0)
                out = self.lm(input_ids=inputs.input_ids.cuda(), attention_mask=mask, position_ids=pos,
                              output_hidden_states=True, use_cache=False, logits_to_keep=1)
                h = out.hidden_states[LAYER][:len(real), -1].double().cpu().numpy()
                scores[real] = (h / np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-8)) @ self.head
                padded += width * len(batch)
                del out
        if not np.isfinite(scores).all():
            raise ValueError("Bad GPU predictions")
        return scores, padded

    def extract(self, items, mode="gated"):
        import torch

        if mode not in ("full", "gated", "off"):
            raise ValueError(mode)
        torch.cuda.synchronize()
        start = time.perf_counter()
        pool = []
        for item in items:
            pool.extend(candidates(item, self.vectorizer, self.models[item["type"]]))
        groups, _ = group_items(pool, items)
        lex = np.array([r["margin"] for r in pool])
        ids = (np.flatnonzero(active(lex, self.cfg)) if mode == "gated" else
               np.arange(len(pool) if mode == "full" else 0))
        scores = np.full(len(pool), self.cfg["head"][0])
        selected = [pool[i] for i in ids]
        ready = time.perf_counter()
        scores[ids], tokens = self.infer(selected)
        torch.cuda.synchronize()
        ranked = time.perf_counter()
        mask = decide(lex, scores, self.cfg)
        answers = [dict(id=k, reply=reply(pool, [i for i in indices if mask[i]]))
                   for k, indices in groups.items()]
        elapsed = time.perf_counter()-start
        return answers, mask, scores, dict(mode=mode, candidates=len(pool), selected=len(ids),
                padded_tokens=tokens, retrieval_s=ready-start, model_s=ranked-ready, elapsed_s=elapsed)


def benchmark(engine):
    import torch
    from deltakd.contract_grade import graders

    path = OUTPUT / "fixed"
    path.mkdir()
    requests = [{k: x[k] for k in ("id", "type", "text")} for x in load("test")]
    engine.extract(requests[:30], "full")
    runs, masks, rows = [], [], []
    for index, mode in enumerate(("off", "gated", "full", "full", "gated")):
        torch.cuda.reset_peak_memory_stats()
        answers, mask, values, timing = engine.extract(requests, mode)
        timing["peak_mib"] = torch.cuda.max_memory_allocated()/2**20
        np.savez_compressed(path / f"{index}.npz", mask=mask, residuals=values)
        with (path / f"{index}.jsonl").open("x") as f:
            for row in answers:
                print(json.dumps(row), file=f)
        print(index, timing, flush=True)
        runs.append(timing)
        masks.append(mask)
        rows.append(answers)
    _, grade, micro = graders("test")
    for timing, mask, answers in zip(runs, masks, rows, strict=True):
        out = grade(mask)
        if answers != [dict(id=x["item"], reply=x["reply"]) for x in out]:
            raise ValueError("Scored answer differs from actual output")
        p, r, f1 = micro(out)
        timing.update(precision=p, recall=r, f1=f1, changed=int((mask != masks[2]).sum()),
                      changed_answers=sum(a != b for a, b in zip(answers, rows[2], strict=True)))
    (path / "times.json").write_text(json.dumps(runs, indent=2, allow_nan=False))
    print("Done", [(x["mode"], x["f1"], x["changed"]) for x in runs])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--section", type=Path)
    parser.add_argument("--clause", default="Governing Law", choices=definitions())
    args = parser.parse_args()
    if args.benchmark:
        if args.section:
            parser.error("Choose demo or benchmark")
        return benchmark(Extractor())
    text = (args.section.read_text(encoding="utf-8") if args.section else
            "Notices must be given in writing. This agreement shall be governed by the laws "
            "of the State of California. Each party shall bear its own costs.")
    if not 0 < len(text) <= 12000:
        parser.error("Provide one nonempty contract section of at most 12,000 characters")
    output, _, _, timing = Extractor().extract([dict(id=0, text=text, type=args.clause)])
    print(output[0]["reply"])
    print(json.dumps(timing))


if __name__ == "__main__":
    main()
