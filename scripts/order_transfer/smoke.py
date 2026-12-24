"""Independently replay the first canonical batch and test one-order inference."""
import json
import numpy as np
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM
from capture import REVISIONS, encode, LETTERS
from data import ROOT, save
from predict import predict


def vanilla(rows):
    name,rev=REVISIONS['student']
    tok=AutoTokenizer.from_pretrained(name,revision=rev,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(name,revision=rev,local_files_only=True,
        dtype=torch.float16,attn_implementation="sdpa").cuda().eval()
    # Rebuild the same first 64 positions from raw text with no attention hooks.
    subset = [(i,r,encode(tok,row,r)[0]) for i,row in enumerate(rows) for r in range(4)]
    batch=sorted(subset,key=lambda x:len(x[2]))[:64]
    width=((len(batch[-1][2])+7)//8)*8
    assert width*64<=7168
    ids=[tok.encode(c,add_special_tokens=False)[0] for c in LETTERS]
    inputs=torch.tensor([[tok.pad_token_id]*(width-len(a))+a for _,_,a in batch],device="cuda")
    mask=torch.tensor([[0]*(width-len(a))+[1]*len(a) for _,_,a in batch],device="cuda")
    with torch.inference_mode():
        out=model.model(input_ids=inputs,attention_mask=mask,
            position_ids=(mask.cumsum(-1)-1).clamp_min(0),use_cache=False)
        pred=(out.last_hidden_state[:,-1].float() @ model.lm_head.weight[ids].float().T).cpu().numpy()
    with np.load(ROOT/'test_student.npz') as z:
        ref=z['logits']
    expected=np.array([np.roll(ref[i,r],-r) for i,r,_ in batch])
    np.testing.assert_allclose(pred,expected,atol=1e-4,rtol=1e-5)
    return float(np.max(abs(pred-expected)))


def main():
    rows=json.loads((ROOT/'test.json').read_text())
    delta=vanilla(rows)
    print('Uninstrumented logit check',delta)
    torch.cuda.empty_cache()
    idx=np.arange(0,len(rows),19)
    stripped=[dict(question=rows[i]['question'],options=rows[i]['options']) for i in idx]
    dest=ROOT/'example_inputs.json'
    save(dest,stripped)
    predictions=predict(dest,'demo_check')
    result=np.array([LETTERS.index(r['choice']) for r in predictions])
    with np.load(ROOT/'scores.npz') as f:
        expected=f['aligned'][idx,0].argmax(1)
        values=f['aligned'][idx,0]
    changes=int((expected!=result).sum())
    subset=np.array([r['label'] for r in rows])[idx]
    info=dict(n=len(idx),changed=changes,unmodified_max_error=delta,
              max_score_drift=float(np.max(abs(values-np.array([r['scores'] for r in predictions])))),
              correct=int((result==subset).sum()),prior_correct=int((expected==subset).sum()))
    print(info)
    save(ROOT/'demo_check_summary.json',info)


if __name__=='__main__':
    main()
