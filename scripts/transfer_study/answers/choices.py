"""One-pass answer scoring for 3, 5 or 8 options. Uses the first registered training draw."""
from pathlib import Path
import json
import numpy as np
import torch
from transformers import AutoTokenizer, AutoConfig, AutoModel

HERE = Path(__file__).resolve().parent
MODEL = "Qwen/Qwen3-0.6B"
REV = "c1899de289a04d12100db370d81485cdf75e47ca"
LETTERS = "ABCDEFGH"
DATA = {3: "social", 5: "csqa", 8: "qasc"}


def clean(s):
    if not isinstance(s, str) or not s.strip() or "<|" in s or "|>" in s:
        raise ValueError("Use ordinary, nonempty text.")
    return " ".join(s.split())


class Choices:
    def __init__(self, depth=28, offline=False):
        if depth not in (20,28):
            raise ValueError("Select depth 20 or 28.")
        self.taps = (14,20) if depth==20 else (14,20,25,28)
        self.depth = depth
        self.mappings = {}
        kw = dict(revision=REV,local_files_only=offline,trust_remote_code=False)
        self.tok = AutoTokenizer.from_pretrained(MODEL, **kw)
        cfg = AutoConfig.from_pretrained(MODEL, **kw)
        cfg.num_hidden_layers = depth
        cfg.layer_types = cfg.layer_types[:depth]
        model, loaded = AutoModel.from_pretrained(MODEL, config=cfg, **kw, use_safetensors=True,
                         device_map={"":"cuda:0"}, dtype=torch.float16, attn_implementation="sdpa",
                         output_loading_info=True)
        if loaded["missing_keys"] or loaded["mismatched_keys"]:
            raise RuntimeError("Backbone revision mismatch.")
        assert len(model.layers)==depth
        if depth!=28:
            model.norm = torch.nn.Identity()
        self.net = model.eval()
        self.activations = {}
        def tap(k):
            def capture(mod, inputs, value):
                self.activations[k] = value[:, -1, :].contiguous()
            return capture
        self.hooks = [model.layers[n-1].register_forward_hook(tap(n)) for n in self.taps[:-1]]

    def parameters(self, count):
        if count not in self.mappings:
            if count not in DATA:
                raise ValueError("Expected three, five or eight options.")
            with np.load(HERE / f"{DATA[count]}_{self.depth}.npz", allow_pickle=False) as f:
                w, b = f["w"], f["b"]
                assert w.shape[1:]==(count,len(self.taps)*1024) and w.shape[:2]==b.shape
                self.mappings[count] = (torch.as_tensor(w,device="cuda"),torch.as_tensor(b,device="cuda"),
                                        tuple(f["names"].tolist()))
        return self.mappings[count]

    def encode(self, question, options):
        lines = [clean(q) for q in question.splitlines() if q.strip()]
        opts = list(map(clean,options))
        if not lines or len(set(s.casefold() for s in opts))!=len(opts) or len(opts) not in DATA:
            raise ValueError("Use one prompt and 3, 5 or 8 different answers.")
        content = "\n".join(lines) + "\n" + "\n".join(f"{a}. {s}" for a,s in zip(LETTERS,opts))
        content += "\nChoose the best answer. Reply with the option letter only."
        text = self.tok.apply_chat_template([dict(role="user",content=content)],tokenize=False,
                    add_generation_prompt=True,enable_thinking=False)
        seq = self.tok.encode(text,add_special_tokens=False)
        if len(seq)>192:
            raise ValueError("The wrapped question exceeds 192 tokens.")
        return seq

    @torch.inference_mode()
    def scores(self, question, options):
        k = len(options)
        w,b,names = self.parameters(k)
        seq = self.encode(question, options)
        width = 8*((len(seq)+7)//8)
        ids = torch.tensor([[self.tok.pad_token_id]*(width-len(seq))+seq],device="cuda")
        mask = (torch.arange(width,device="cuda")[None,:]>=width-len(seq)).long()
        self.activations.clear()
        h = self.net(input_ids=ids, attention_mask=mask, use_cache=False,
                     position_ids=(mask.cumsum(1)-1).clamp_min(0)).last_hidden_state
        self.activations[self.depth] = h[:, -1, :]
        x = torch.cat([self.activations[n] for n in self.taps],dim=1)
        self.activations.clear()
        z = (w*x.double()).sum(-1)+b
        if not torch.isfinite(z).all():
            raise ValueError("Non-finite score.")
        return {key: row for key,row in zip(names,z.cpu().numpy().tolist(),strict=True)}

    def answer(self,question,options):
        v = self.scores(question,options)
        return {name: options[int(np.argmax(z))] for name,z in v.items()}


if __name__=="__main__":
    model = Choices()
    q = "A worker left the office and walked home.\nWhere did they most likely go?"
    choices = ["A mountain", "Their home", "An airport"]
    print(json.dumps(model.answer(q,choices), indent=2))
