"""Independent choice scores, primary controls and exploratory calibration plots."""
from pathlib import Path
import numpy as np
import pandas as pd
from chartstyle import (INK, QUIET, RULE, TEAL, BLUE, ORANGE, PLUM, MUTED, sheet, axis,
                        finish, point, bars)

ROOT = Path("mc/summary")


def study():
    t = pd.read_csv(ROOT/"macro.csv").set_index("model")*100
    effects = pd.read_csv(ROOT/"contrasts.csv", keep_default_na=False)
    effects = effects[effects.primary].set_index("control")
    fig = sheet("Independent check    /    Multiple choice",
        "Teacher scores helped more than hidden features",
        "4,009 questions across three public validation sets. Each dataset has equal weight. One answer order per prediction.")
    left = fig.add_axes([.075,.235,.37,.47])
    axis(left, "Accuracy by training budget", "y", "Mean accuracy", True)
    x = np.arange(3)
    for model, label, color in (("aligned","Feature transfer", BLUE), ("matched","Score transfer", TEAL),
                                ("gold","Labels alone", MUTED)):
        values = [t.loc[f"20/{model}/{b}","accuracy"] for b in [16,64,256]]
        left.plot(x, values, marker="o", lw=2.5, markersize=7, label=label, color=color)
    left.set_xticks(x,["16","64","256"])
    left.set_xlim(-.15,2.15)
    left.set_ylim(17.5,44)
    left.legend(fontsize=10, ncols=2, loc="upper left", borderpad=.1, columnspacing=.9, handlelength=1.5)
    left.set_xlabel("Labeled training questions per dataset")
    right = fig.add_axes([.623,.235,.307,.47])
    axis(right, "Feature transfer minus each control", "x", "Difference in percentage points")
    right.axvline(0, color=QUIET, lw=1)
    right.set_yticks(np.arange(4), ["Matched scores", "Tuned scores", "Shuffled features", "Labels alone"])
    right.set_ylim(3.52,-.52)
    right.set_xlim(-4,12)
    right.set_xticks([-4,0,4,8,12])
    for j, key in enumerate(("matched","tuned_score","null","gold")):
        r = effects.loc[key]
        col = ORANGE if r.crossed_hi<0 else TEAL if r.crossed_lo>0 else QUIET
        bars(right,j,r.difference,r.crossed_lo,r.crossed_hi,col)
        right.text(r.difference,j-.22,point(r.difference),ha="center",va="center",size=11,color=col,weight="bold")
    finish(fig, "choice_study",
      "Both panels use the 20-block student. The intervals resample questions and 32 paired training draws, averaging all three budgets.",
      "The shuffled control keeps the same score relationships. Its interval includes zero. These are adapted tasks with randomized options.")


def calibration():
    src = pd.read_csv(ROOT/"ordering.csv").set_index(["domain","model"])
    files = pd.read_csv(ROOT/"calibration.csv").set_index(["left","right"])
    delta = files.loc[("student/centered","student/raw")]
    u = pd.read_csv(ROOT/"macro.csv").set_index("model")*100.
    fig = sheet("Diagnostic    /    Response bias",
        "Correcting letter preferences raised accuracy by 12.85 points",
        "Frozen Qwen3-0.6B with all 28 blocks. Subtract each answer letter’s average training score before choosing an option.")
    for j, (metric, title) in enumerate((("single", "Correct answers"),("same_answer","Same answer after rotation"))):
        left = fig.add_axes([.154+.47*j,.242,.30,.46])
        axis(left, title, "x", "Share of questions", True)
        left.set_yticks(np.arange(3),["QASC", "CommonsenseQA", "Social IQa"])
        left.set_xlim(0,70)
        left.set_ylim(2.48,-.48)
        for i, g in enumerate(("qasc","csqa","social")):
            x1,x2 = (src.loc[(g,"student/"+a),metric]*100. for a in ("raw","centered"))
            left.plot([x1,x2],[i,i],lw=3,c=RULE)
            for a, value, color, name in [(0,x1,QUIET,"Raw"),(1,x2,TEAL,"Corrected")]:
                left.scatter([value],[i],s=80,c=color,zorder=4,label=name if i==0 else None)
                left.text(value, i+.222 if a==0 else i-.235, f"{value:.1f}%", ha="center", va="center",
                          size=10.8, weight="bold", color=color)
    fig.legend(*fig.axes[0].get_legend_handles_labels(),loc="upper right", ncol=2,
               bbox_to_anchor=(.922,.797), columnspacing=.7, handletextpad=.1, fontsize=10)
    finish(fig,"choice_bias",
      f"Equal-dataset average, {u.loc['student/raw','accuracy']:.2f}% to {u.loc['student/centered','accuracy']:.2f}%. "
      f"Paired 95% interval for the change, {point(delta.fixed_lo)} to {point(delta.fixed_hi)} points. No training labels used.",
      "The rotation moves every option by one position. Agreement can include two wrong answers. This is a calibration baseline.")


if __name__=="__main__":
    study()
    calibration()
