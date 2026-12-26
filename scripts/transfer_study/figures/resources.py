"""Stage-level observations. Durations overlap and must not be added into billable time."""
from pathlib import Path
import csv
import json

from registry import DIR, read
from replicate import SEEDS, ARMS, model_dir
from restore_study import fingerprint


def main():
    ledger = []
    def add(phase, tag, src, data=None, count=None):
        d = data if data is not None else read(src)
        field = lambda *names: next((d[k] for k in names if k in d),None)
        secs = field("elapsed","seconds")
        peak = field("peak_mib","allocated_mib","gpu_mib")
        assert secs is not None and secs>0.
        ledger.append(dict(stage=phase, job=tag, seconds=secs, source=str(src), sha256=fingerprint(src),
                     rows=count if count is not None else field("n","rows","total"),
                     tokens=d.get("tokens"), peak_allocated_mib=peak, steps=d.get("steps")))
    for p in ("train_teacher","train_student","reverse_student","dev_student"):
        add("base cache",p,f"run/{p}.json")
    for seed in SEEDS:
        for arm in ARMS:
            p = model_dir(seed)/(arm+"_epochs.json")
            add("adapter training",f"{seed}_{arm}",p,read(p)[-1],count=4608)
    for p in sorted(Path("out/adapter").glob("*.json")):
        add("adapter scoring with readout fit",p.stem,p)
    for p in ("panel_student","inverted_student","train_own","train_large","dev_large","panel_large",
              "panel_teacher","train_nli","dev_nli","panel_nli"):
        add("frozen responses",p,f"out/{p}.json")
    for p in ("low","full"):
        add("many fitted readouts",p,f"fit/{p}.json",count=4608)
    for p in ("delta20","ordered25","one_delta20"):
        add("packaged replay",p,f"out/live/{p}.json")
    for p in sorted(Path("mc/cache").glob("*.json")):
        add("choice responses",p.stem,p)
    for p in sorted(Path("mc/weights").glob("*.json")):
        add("many choice readouts",p.stem,p,count=768)
    with (DIR/"resources.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(ledger[0]))
        w.writeheader()
        w.writerows(ledger)
    for phase in sorted(set(x["stage"] for x in ledger)):
        stage = [x for x in ledger if x["stage"]==phase]
        print(phase,len(stage),max(x["peak_allocated_mib"] or 0 for x in stage))


if __name__=="__main__":
    main()
