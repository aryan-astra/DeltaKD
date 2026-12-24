"""Cache per-option internal evidence without labels or teacher calls at deployment."""
import argparse
import json
import time

from data import ROOT, digest, save

REVISIONS = {
    'student': ('Qwen/Qwen3-0.6B', 'c1899de289a04d12100db370d81485cdf75e47ca'),
    'teacher': ('Qwen/Qwen3-1.7B', '70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'),
}
LETTERS = 'ABCD'


def encode(tokenizer, row, rotation):
    # Text options move left. We reverse this permutation on all model outputs.
    options = row['options']
    text = 'Answer this science question. Reply with only the letter A, B, C, or D.\n'
    text += row['question'] + '\n'
    anchors = []
    for i, letter in enumerate(LETTERS):
        option = options[(i+rotation) % 4]
        start = len(text)
        text += letter + '. ' + option
        anchors.append((start, start+3, len(text)-1))
        text += '\n'
    chat = tokenizer.apply_chat_template([{'role': 'user', 'content': text.rstrip()}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False)
    base = chat.index(text.rstrip())
    tokens = tokenizer(chat, add_special_tokens=False, return_offsets_mapping=True)
    lookup = {x-base:j for j,(a,b) in enumerate(tokens.offset_mapping) for x in range(a,b)}
    pos = [[lookup[x] for x in group] for group in anchors]
    return tokens.input_ids, pos


def collect(role, splits, rotations):
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    torch.set_num_threads(2)
    model_id, revision = REVISIONS[role]
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision, local_files_only=True)
    ids = [tok.encode(c, add_special_tokens=False) for c in LETTERS]
    assert all(len(x)==1 for x in ids)
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, local_files_only=True,
        dtype=torch.float16, attn_implementation='sdpa').cuda().eval()
    letter_w = model.lm_head.weight[[x[0] for x in ids]].float()
    base = model.model
    original = ALL_ATTENTION_FUNCTIONS['sdpa']
    buf = []

    def last_query(module, query, key, value, mask, **kwargs):
        # Only gather three keys per option. Keep all other attention operations unchanged.
        b, heads, _, dim = query.shape
        k = key.transpose(1,2)[batch_ix, offsets].transpose(1,2)
        q = query[:, :, -1].reshape(b, key.size(1), -1, dim)
        scores = (q @ k.transpose(-1, -2)) * module.scaling
        buf.append(scores.reshape(b, heads, 4, 3).permute(0,2,3,1))
        return original(module, query, key, value, mask, **kwargs)

    from transformers import AttentionInterface
    AttentionInterface.register("deltakd_probe", last_query)
    # Preserve SDPA mask creation by switching only the dispatch inside each attention call.
    import copy
    for layer in base.layers:
        layer.self_attn.config = copy.copy(layer.self_attn.config)
        layer.self_attn.config._attn_implementation = 'deltakd_probe'

    for split in splits:
        dest = ROOT / (split+'_'+role+'.npz')
        if dest.exists():
            raise FileExistsError(dest)
        start = time.monotonic()
        source = ROOT / (split+'.json')
        items = json.loads(source.read_text())
        seq = [encode(tok, row, r) for row in items for r in range(rotations)]
        n = len(seq)
        print(role, split, n, max(len(s[0]) for s in seq), flush=True)
        order = sorted(range(n), key=lambda i:len(seq[i][0]))
        feat = None
        logits = np.empty((n,4), dtype=np.float32)
        pos = 0
        padded = 0
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            while pos<n:
                block = order[pos:pos+64]
                while len(block) > 1 and len(block)*len(seq[block[-1]][0])>7168:
                    block.pop()
                width = (len(seq[block[-1]][0])+7)//8*8
                inputs = np.full((len(block),width), tok.pad_token_id, dtype=np.int64)
                anchors = np.empty((len(block),4,3),dtype=np.int64)
                mask = np.zeros_like(inputs)
                for j,i in enumerate(block):
                    tokens, a = seq[i]
                    inputs[j,-len(tokens):] = tokens
                    mask[j,-len(tokens):] = 1
                    anchors[j] = np.asarray(a)+width-len(tokens)
                offsets = torch.from_numpy(anchors.reshape(len(block),12)).cuda()
                batch_ix = torch.arange(len(block),device='cuda')[:,None]
                att = torch.from_numpy(mask).cuda()
                buf.clear()
                out = base(input_ids=torch.from_numpy(inputs).cuda(),attention_mask=att,
                    position_ids=(att.cumsum(-1)-1).clamp_min(0), use_cache=False)
                pred = out.last_hidden_state[:,-1].float() @ letter_w.T
                assert len(buf)==len(base.layers)
                # Concatenate layer heads, keeping order (letter, first word, last word).
                x = torch.cat(buf, dim=-1).cpu().numpy()
                if feat is None:
                    feat = np.empty((n,*x.shape[1:]),dtype=np.float16)
                feat[block] = x
                logits[block] = pred.cpu().numpy()
                padded += inputs.size
                pos += len(block)
                if pos==len(block) or pos//1024 != (pos-len(block))//1024:
                    print(pos, '/', n, round(time.monotonic()-start,2), flush=True)
                del out
        assert np.isfinite(feat).all() and np.isfinite(logits).all()
        def align(a):
            z = a.reshape(len(items),rotations,*a.shape[1:])
            for r in range(rotations):
                z[:,r] = np.roll(z[:,r], r, axis=1)
            return z
        seconds = time.monotonic()-start
        np.savez(dest, x=align(feat), logits=align(logits))
        save(dest.with_suffix('.json'), dict(seconds=seconds, role=role, split=split, revision=revision,
            input=digest(source), output=digest(dest), rotations=rotations, padded=padded,
            tokens=sum(len(a) for a,_ in seq), gpu=torch.cuda.get_device_name(),
            peak_mib=torch.cuda.max_memory_allocated()/2**20))
        print('saved',dest,seconds,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('role', choices=list(REVISIONS))
    parser.add_argument('splits',nargs='+')
    parser.add_argument('--rotations',type=int, choices=(1,4),default=4)
    args = parser.parse_args()
    collect(args.role,args.splits,args.rotations)
