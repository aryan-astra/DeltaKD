"""Verify the released single models on the panel with physically shorter students."""
import gc
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from package.delta import Delta, pad, tokens, DOMAINS
from build_package import HEADS
from student_space import BUDGETS, REPEATS, cache
from restore_study import fingerprint

ART = Path("out/live")


@torch.inference_mode()
def live(which):
    start = time.monotonic()
    model = Delta(which, offline=True)
    r = json.loads(Path("blind/cases.json").read_text())
    tok = model.tokenizer
    text = [tokens(tok, k["a"], k["b"], k["domain"] in ("qqp", "mqp")) for k in r]
    sizes = np.array([len(v) for v in text])
    with np.load("out/panel_student.npz") as f:
        assert np.array_equal(sizes, f["lengths"])
        tap_count = len(model.taps)
        check = f["states"][:, :tap_count].reshape(len(r), -1).astype("d")
    dom = np.array([DOMAINS.index(k["domain"]) if k["domain"] in DOMAINS else 3 for k in r])
    order = np.argsort(sizes, kind="stable")
    w, b = model.weights.cpu().numpy(), model.offset.cpu().numpy()
    expected = np.empty(len(dom))
    for k in range(4):
        ix = dom == k
        expected[ix] = check[ix] @ w[k] + b[k]
    del check
    data = np.empty(len(dom))
    for j in range(0, len(order), 48):
        ix = order[j:j+48]
        batch = pad([text[i] for i in ix], tok.pad_token_id)
        data[ix] = model.forward(batch, torch.tensor(dom[ix], device="cuda")).cpu().numpy()
        if j % 4800 == 0:
            print(which, j, round(time.monotonic()-start, 1), flush=True)
    assert np.isfinite(data).all() and np.corrcoef(expected, data)[0, 1] > .999
    # Separately verify a single unpadded request, since results can depend on batch shape.
    rng = np.random.default_rng(38436)
    few = rng.choice(len(dom), 160, replace=False)
    solo = np.array([model.predict(r[i]["a"], r[i]["b"], r[i]["domain"] in ("mqp", "qqp"),
                                   DOMAINS[dom[i]])["margin"] for i in few])
    assert np.isfinite(solo).all()
    path = ART / f"{which}.npz"
    np.savez(path, live=data, cached=expected, solo=solo, subset=few)
    info = dict(name=which, seconds=time.monotonic()-start, blocks=model.depth, rows=len(r),
                params=sum(p.numel() for p in model.model.parameters()), sha256=fingerprint(path),
                code=fingerprint("package/delta.py"), head=fingerprint(f"package/{which}.npz"),
                maximum_change=float(abs(data-expected).max()),
                decision_changes=int(((data > 0) != (expected > 0)).sum()),
                single_n=len(few), single_changes=int(((solo > 0) != (expected[few] > 0)).sum()))
    path.with_suffix(".json").write_text(json.dumps(info, indent=2))
    print(info, flush=True)


if __name__ == "__main__":
    ART.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    for which in sys.argv[1:]:
        assert which in HEADS
        live(which)
        gc.collect()
        torch.cuda.empty_cache()
