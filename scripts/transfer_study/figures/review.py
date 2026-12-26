"""Print small, labeled review tables without using the panel for model selection."""
from pathlib import Path
import sys
import pandas as pd
from figures.primary_charts import table

pd.set_option("display.width",220)


def core():
    m = table("leaderboard").set_index("model")
    rows = ["low/aligned/64","low/score/64","low/score_matched/64","low/gold/64","low/self_only/64",
            "low/gold20/256","low/gold28/256","low/large_aligned/64","low/large_score/64",
            "live/delta20","live/ordered25","full/ordered28","full/ordered20","full/teacher_aligned",
            "ref/student","ref/student_raw","ref/teacher","ref/large","ref/teacher_calibrated",
            "ref/large_calibrated","ref/nli"]
    print(m.loc[rows,["accuracy","outside_balanced","yes_recall","no_recall","tp","fp","fn","tn"]]
            .round(5).to_string())
    s=table("metrics").pivot(index="model",columns="subset",values="accuracy")
    print((100*s.loc[rows[:15]+["ref/teacher","ref/large","ref/nli"],["qqp","paws","redis",
          "public_origin","paws_public","paws_unused","pit","mqp","opus","stsh"]]).round(2).to_string())
    r = table("paired")
    print(r[r.family.isin(["primary","specificity","practical"])][["comparison","difference","fixed_lo",
          "fixed_hi","crossed_lo","crossed_hi","crossed_adj_lo","crossed_adj_hi","wins","passed"]]
          .round(4).to_string(index=False))


def outcomes():
    s = table("leaderboard").set_index("model")
    for a in ("aligned","score","score_matched","gold","gold_matched","gold20","gold28",
              "partial","hidden_only","reverse","self_only","self_score","large_aligned","large_score"):
        z = s.loc[[f"low/{a}/{n}" for n in [16,64,256]], "accuracy"].to_numpy()*100
        print(a,z.round(4),round(z.mean(),4))
    names = ["features","scores","labels","shuffle"]
    for head in ("direct","adj","matched","ordered"):
        c = s.loc[[f"adapter/{a}/{head}" for a in names]]
        print(head,(100*c[["accuracy","outside_balanced","yes_recall","no_recall"]]).round(3).to_string())
    rows = ["one_order","ordinary","fake_order","ordered14","ordered20","ordered25",
            "ordered28","teacher_aligned","teacher_score","teacher_null","large_aligned","large_score"]
    a = s.loc[["full/"+n for n in rows],["accuracy","swap_change","both_correct","averaged_order_acc"]]
    print((a.astype(float)*100).round(3).to_string())
    t = table("paired")
    report = t[(t.family.isin(["diagnostic","ordered","full","by_budget"]))][
               ["comparison","difference","crossed_lo","crossed_hi","wins"]]
    print(report.round(3).to_string(index=False))


def extra():
    for name in ("source_matrix","rotation_effects","random_effects","single_intervals"):
        t=table(name)
        if name=="rotation_effects":
            t = t[(t.control.isin(["spectrum","restricted"]))|(t.budget=="all")]
        print(name)
        print(t.round(3).to_string(index=False))
    d=table("costs")
    print(d[(d.subset=="main")&(d.left.isin(["adapter/features/direct","low/aligned/64"]))]
         [["left","right","extra_matches","extra_false_accepts","break_even"]].round(3).to_string(index=False))


if __name__=="__main__":
    {"core":core,"outcomes":outcomes,"extra":extra}[sys.argv[1]]()
