"""DeltaKD single-pass inference, no training data, prior archive or teacher required."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer

HERE = Path(__file__).resolve().parent
MODEL = "Qwen/Qwen3-0.6B"
REV = "c1899de289a04d12100db370d81485cdf75e47ca"
DOMAINS = ("qqp", "paws", "redis", "other")
TAPS = (14, 20, 25, 28)


def request(a, b, question):
    parts = [" ".join(v.split()) for v in (a, b)]
    if any(not t or "<|" in t or "|>" in t for t in parts):
        raise ValueError("Provide two nonempty texts without chat control markers.")
    tail = ("Would the same answer satisfy both questions because they mean the same thing?"
            if question else "Do these sentences have the same meaning?")
    return f"First: {parts[0]}\nSecond: {parts[1]}\n{tail} Reply with exactly one word, Yes or No."


def tokens(tok, a, b, question):
    msg = request(a, b, question)
    template = tok.apply_chat_template([dict(role="user", content=msg)], tokenize=False,
                                        add_generation_prompt=True, enable_thinking=False)
    values = tok.encode(template, add_special_tokens=False)
    if len(values) > 160:
        raise ValueError(f"Input has {len(values)} tokens. The measured limit is 160.")
    return values


def pad(seqs, pad_id):
    n = (max(map(len, seqs)) + 7) // 8 * 8
    batch = torch.tensor([[pad_id]*(n-len(s)) + s for s in seqs], device="cuda")
    lengths = torch.tensor(list(map(len, seqs)), device="cuda")
    mask = (torch.arange(n, device="cuda")[None, :] >= n-lengths[:, None]).long()
    return dict(input_ids=batch, attention_mask=mask, position_ids=(mask.cumsum(1)-1).clamp_min(0),
                use_cache=False)


class Delta:
    def __init__(self, head, offline=False):
        spec = np.load(HERE / f"{head}.npz", allow_pickle=False)
        self.depth = int(spec["depth"])
        self.taps = [k for k in TAPS if k <= self.depth]
        assert self.depth in TAPS and spec["w"].shape == (4, len(self.taps)*1024)
        self.weights = torch.as_tensor(spec["w"].copy(), dtype=torch.float64, device="cuda")
        self.offset = torch.as_tensor(spec["bias"].copy(), dtype=torch.float64, device="cuda")
        kw = dict(revision=REV, trust_remote_code=False, local_files_only=offline)
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL, **kw)
        config = AutoConfig.from_pretrained(MODEL, **kw)
        config.num_hidden_layers = self.depth
        config.layer_types = config.layer_types[:self.depth]
        model, report = AutoModel.from_pretrained(MODEL, config=config, **kw, use_safetensors=True,
              attn_implementation="sdpa", dtype=torch.float16, device_map={"": "cuda:0"},
              output_loading_info=True)
        assert not report["missing_keys"] and not report["mismatched_keys"]
        assert len(model.layers) == self.depth
        if self.depth != 28:
            # Historical tap features are pre-final-RMSNorm except at block 28.
            model.norm = torch.nn.Identity()
        self.model = model.eval()
        self.captured = {}
        def take(k):
            def read(layer, inputs, out):
                self.captured[k] = out[:, -1, :].contiguous()
            return read
        self.hooks = [model.layers[k-1].register_forward_hook(take(k)) for k in self.taps[:-1]]

    @torch.inference_mode()
    def forward(self, data, groups):
        self.captured.clear()
        h = self.model(**data).last_hidden_state[:, -1, :]
        self.captured[self.depth] = h
        x = torch.cat([self.captured[k] for k in self.taps], dim=1)
        self.captured.clear()
        return (x.double()*self.weights[groups]).sum(1) + self.offset[groups]

    def predict(self, a, b, question, domain="other"):
        seq = tokens(self.tokenizer, a, b, question)
        ix = torch.tensor([DOMAINS.index(domain)], device="cuda")
        score = float(self.forward(pad([seq], self.tokenizer.pad_token_id), ix)[0])
        if not np.isfinite(score):
            raise FloatingPointError("Invalid model output")
        return {"same_meaning": score > 0, "margin": score, "blocks": self.depth}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test a pair on a CUDA Colab runtime.")
    parser.add_argument("first")
    parser.add_argument("second")
    parser.add_argument("--questions", action="store_true")
    parser.add_argument("--domain", choices=DOMAINS, default="other")
    parser.add_argument("--head", choices=["delta20", "delta20_256", "ordered25", "ordered28",
                                          "gold20", "large20"], default="delta20")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    model = Delta(args.head, args.offline)
    print(json.dumps(model.predict(args.first, args.second, args.questions or args.domain == "qqp",
                                   args.domain)))
