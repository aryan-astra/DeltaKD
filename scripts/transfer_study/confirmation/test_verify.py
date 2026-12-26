"""Compare the minimised verifier with the full protocol on fabricated labels."""
import json
import hashlib
import tempfile
import shutil
from pathlib import Path
from unittest.mock import patch

import numpy as np

from confirmation import verify
from confirmation.grade import ALL, outcomes, paired


def main():
    rng=np.random.default_rng(41231)
    counts=[96,96,32,32,96,96]
    g=np.repeat([0,0,1,1,2,2],counts)
    y=np.repeat([False,True]*3,counts)
    output={}
    expected={}
    for pool in ("existing","pool_1"):
        z={k:rng.random((3,32,len(g)))>rng.uniform(.1,.9) for k in ALL}
        with patch("confirmation.grade.decision",side_effect=lambda p,name:z[name]):
            ok,_,_,_=outcomes(pool,g,y)
        entries,_,_,_=paired(pool,ok,g,y,128)
        for row in entries:
            if row["question"]=="diagnostic":
                continue
            key="|".join((pool,row["left"],row["right"],row["source"]))
            expected[key]={"difference":row["difference"],"passed":bool(row["passed"]),
                           "limits":[row[f] for f in ("fixed_adj_lo","fixed_adj_hi","crossed_adj_lo",
                                                     "crossed_adj_hi")]}
        for k in ("adaptive",*verify.TESTS):
            output[pool+"_"+k]=np.packbits(ok[k],axis=2)
    with tempfile.TemporaryDirectory() as d:
        root=Path(d)
        np.savez(root/"bits.npz",**output)
        digest=hashlib.sha256((root/"bits.npz").read_bytes()).hexdigest()
        (root/"spec.json").write_text(json.dumps(dict(bits=digest,expected=expected,cells=counts)))
        with patch.object(verify,"ROOT",root):
            verify.run(reps=256)
            result=json.loads((root/"verification.json").read_text())
            assert result["contrasts"]==20 and result["all_point_estimates_match"]
    print("All independent point estimates verified on unequal synthetic cells")


if __name__=="__main__":
    main()
