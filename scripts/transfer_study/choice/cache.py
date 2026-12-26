"""Two known permutations of each problem. Extract only frozen responses, no label file."""
import time
from pathlib import Path
import sys
import numpy as np
import torch

from capture import load_model
from choice.data import DATASETS, ROOT, LETTERS, prompt
from components import read
from items import encode, save
from prefix import layout
from restore_study import fingerprint
from preload import REVISIONS


@torch.inference_mode()
def collect(m, tok, role, g, split, weight):
    stem = ROOT / "cache" / f"{role}_{g}_{split}"
    dest, info = stem.with_suffix(".npz"), stem.with_suffix(".json")
    src = ROOT / f"{g}_{split}.json"
    assert fingerprint(src) == read(ROOT / "release.json")["files"][str(src)]
    if info.exists():
        assert fingerprint(dest) == read(info)["sha256"] and read(info)["src"] == fingerprint(src)
        return
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    rows = read(src)
    k = DATASETS[g][2]
    seq = [encode(tok, prompt(row, i)) for row in rows for i in (0, 1)]
    lengths = np.array(list(map(len, seq)))
    assert max(lengths) <= 192
    sort = np.argsort(lengths, kind="stable")
    taps = {}
    need = role == "student" or split == "train"
    hidden = np.empty((len(seq), 4, weight.shape[1]), dtype="e") if need else None
    raw = np.empty((len(seq), k), dtype="f")
    def tap(number):
        def get(module, inputs, output):
            taps[number] = output[:, -1, :].contiguous()
        return get
    hooks = [m.model.layers[i-1].register_forward_hook(tap(i)) for i in (14, 20, 25)] if need else []
    batch = 48 if role == 'student' else 24
    try:
        for offset in range(0, len(sort), batch):
            ix = sort[offset:offset+batch]
            width, mask, position = layout(lengths[ix])
            ids = torch.tensor([[tok.pad_token_id]*(width-len(seq[j]))+seq[j] for j in ix], device="cuda")
            h = m.model(input_ids=ids, attention_mask=mask, use_cache=False, position_ids=position)
            taps[28] = h.last_hidden_state[:, -1, :].contiguous()
            raw[ix] = (taps[28].float() @ weight[:k].T).cpu().numpy()
            if need:
                hidden[ix] = torch.stack([taps[p] for p in (14, 20, 25, 28)], dim=1).cpu().numpy()
            del h
    finally:
        for hook in hooks:
            hook.remove()
    data = dict(logits=raw.reshape(-1, 2, k), lengths=lengths.reshape(-1, 2))
    if need:
        data["h"] = hidden.reshape(len(rows), 2, 4, -1)
    assert all(np.isfinite(v).all() for v in data.values())
    np.savez(dest, **data)
    meta = dict(role=role, model=REVISIONS[role], source=g, split=split, n=len(rows),
                elapsed=time.monotonic()-start, tokens=int(lengths.sum()), src=fingerprint(src),
                sha256=fingerprint(dest), peak_mib=torch.cuda.max_memory_allocated()/2**20)
    save(info, meta)
    print(role, g, split, len(rows), round(meta["elapsed"], 1), meta["sha256"], flush=True)


def main(role):
    m, tok = load_model(role)
    torch.set_num_threads(2)
    ids = [tok.encode(x, add_special_tokens=False) for x in LETTERS]
    assert all(len(x) == 1 for x in ids) and len(set(x[0] for x in ids)) == len(LETTERS)
    weight = m.lm_head.weight[[x[0] for x in ids]].detach().float()
    np.savez(ROOT / "cache" / (role+"_letters.npz"), ids=ids, w=weight.cpu().numpy())
    for split in ("train", "validation"):
        for g in DATASETS:
            collect(m, tok, role, g, split, weight)


if __name__ == "__main__":
    main(sys.argv[1])
