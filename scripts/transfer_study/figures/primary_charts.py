"""Main accuracy and decision contrasts, with deployment cost and label-budget context."""
from pathlib import Path
import numpy as np
import pandas as pd
from chartstyle import (INK, QUIET, RULE, TEAL, BLUE, ORANGE, PLUM, MUTED, sheet, axis, finish,
                        point, bars, plt)

RESULTS = Path("grades")
LABELS = [16,64,256]


def table(name):
    return pd.read_csv(RESULTS/(name+".csv"),keep_default_na=False)


def lines(left, data, series):
    x = np.arange(3)
    data_lines = []
    for stem,label,color,marker in series:
        vals = [data.at[f"low/{stem}/{n}","accuracy"]*100 for n in LABELS]
        data_lines.extend(vals)
        left.plot(x, vals, color=color, marker=marker, label=label, lw=2.6, ms=7, markeredgecolor="white",
                  markeredgewidth=.7)
    left.set_xticks(x,list(map(str,LABELS)))
    left.set_xlim(-.12,2.12)
    left.set_ylim(min(data_lines)-1.8,max(data_lines)+2.7)
    left.set_xlabel("Labeled training pairs per source")
    left.legend(fontsize=9.5,ncol=2,loc="lower left",bbox_to_anchor=(-.03,1.01),handletextpad=.4,
                columnspacing=.88, borderaxespad=0,handlelength=1.65)


def forest(ax, data, names, margin=0., adjusted=False):
    ax.axvline(0,color=QUIET,linewidth=1.)
    if margin!=0:
        ax.axvline(margin,color=ORANGE,linewidth=1.,ls="dashed")
    low,high = [margin,0],[margin,0]
    val = "crossed_adj" if adjusted else "crossed"
    for j,(k,label) in enumerate(names):
        row = data.loc[k]
        lo,hi = row[val+"_lo"],row[val+"_hi"]
        color = TEAL if lo>margin else ORANGE if hi<margin else QUIET
        bars(ax,j,row.difference,lo,hi,color)
        ax.text(row.difference,j-.225,point(row.difference),ha="center",va="center",
                color=color,weight="bold",size=10.,bbox=dict(facecolor="white",lw=0,pad=.65))
        low.append(lo)
        high.append(hi)
    lo, hi = min(low), max(high)
    pad = .115*max(1,hi-lo)
    ax.set_xlim(lo-pad,hi+pad)
    ax.set_ylim(len(names)-.6,-.6)
    ax.set_yticks(np.arange(len(names)),[name for k,name in names])
    ax.tick_params(axis="y",labelsize=10.6)


def main_result():
    data = table("leaderboard").set_index("model")
    tests = table("paired").set_index("comparison")
    fig = sheet("Paraphrases    /    Primary comparison",
        "How much do the teacher’s hidden features add?",
        "12,288 held-out pairs. Each point on the left averages 32 students trained on different subsets of the same pool.")
    left = fig.add_axes([.088,.23,.337,.44])
    axis(left, direction="y",label="Mean accuracy",percent=True)
    lines(left, data, [("aligned","DeltaKD-20",BLUE,"o"), ("score","Tuned scores",TEAL,"s"),
                       ("gold","Labels only",MUTED,"^"),("gold20","Labels + both orders",PLUM,"D")])
    right = fig.add_axes([.64,.23,.296,.508])
    axis(right,"DeltaKD-20 minus each control","x","Accuracy difference in points")
    controls = [("score","Tuned scores"),("score_matched","Matched scores"),
                ("null","Shuffled features"), ("gold","Labels only"), ("gold_matched","Matched labels"),
                ("reverse","Student features")]
    forest(right,tests,[("aligned - "+s,label) for s,label in controls])
    finish(fig,"overview",
         "Right panel averages the three label budgets. Intervals resample pairs and training draws together, at the nominal 95% level.",
         "All students use the first 20 blocks. Transfer uses 4,608 training pairs with teacher signals. Method selection used a shared development set.")


def resources():
    data = table("leaderboard").set_index("model")
    timing = table("latency_summary")
    tests = table("primary").set_index("comparison")
    fig = sheet("Efficiency    /    Shortened models", "What changes when the student stops earlier?",
      "Measured on a single Colab Tesla T4 with identical inputs and randomized model order. Each timing uses 144 calls.")
    left = fig.add_axes([.11,.243,.312,.47])
    axis(left,"Mean time for one pair","x","Milliseconds, batch size one")
    df = timing[timing.batch==1].set_index("model").loc[["delta20","ordered25","ordered28"]]
    for i,(name,row) in enumerate(df.iterrows()):
        c = [BLUE,TEAL,MUTED][i]
        left.barh(i,row.mean_ms,height=.42,color=c)
        left.text(row.mean_ms+.6,i,f"{row.mean_ms:.1f} ms",va="center",weight="bold",color=INK)
    left.set_yticks(range(3),["20 blocks","25 blocks","28 blocks"])
    left.set_xlim(0,df.mean_ms.max()*1.29)
    left.set_ylim(2.52,-.52)
    right = fig.add_axes([.65,.243,.277,.47])
    axis(right,"Accuracy at reduced cost","x","Difference in points")
    forest(right,tests,[
        ("aligned64 - gold20_256","64 vs 256 labels\n20-block reference"),
        ("aligned64 - gold28_256","64 vs 256 labels\n28-block reference"),
        ("ordered25 - ordered28","25 vs 28 blocks\nAll training labels")],margin=-1,adjusted=True)
    finish(fig,"efficiency",
       "The dashed line marks a loss of one point. The adjusted 98.33% intervals on the right include training-draw variation where applicable.",
       "Label counts are per source. The 25- and 28-block readouts use both orders during training. Latency excludes tokenization and loading.")


def variability():
    pairs = table("effects_per_fit")
    r = table("random_effects").set_index("right")
    fig = sheet("Sampling    /    Sensitivity", "Does the result depend on how labels are sampled?",
       "The primary draw balances both answer classes. The second sampler selects by source and a random index, without checking the labels.")
    left = fig.add_axes([.086,.233,.313,.478])
    axis(left,"Balanced sampling, 32 draws","y","Accuracy difference in points")
    left.axhline(0,c=QUIET,lw=.9)
    for i,n in enumerate(LABELS):
        x = pairs[pairs.comparison==f"aligned{n} - score_{n}"].difference.to_numpy()
        assert len(x)==32
        jitter = (np.arange(len(x))*19 % len(x) - 15.5)/92
        left.scatter(i+jitter,x,s=20,c=BLUE,alpha=.65,edgecolors="none")
        left.hlines(np.mean(x),i-.27,i+.27,color=INK,lw=2.7)
    left.set_xticks(range(3),list(map(str,LABELS)))
    left.set_xlim(-.43,2.43)
    left.set_xlabel("Labeled training pairs per source")
    right = fig.add_axes([.645,.233,.293,.478])
    axis(right,"Without class balancing","x","Accuracy difference in points")
    forest(right,r,[("score","Tuned scores"),("matched","Matched scores"),("self","Self-transfer"),
                    ("one20","Labels only"),("both20","Labels + both orders"),("both28_big","256 labels, 28 blocks")])
    finish(fig,"sampling",
       "Each dot compares the same label subset with and without hidden transfer, using tuned scores as the baseline. Horizontal bars mark means.",
       "Right panel compares DeltaKD-20 at 64 labels per source against the listed controls. Intervals resample examples and draws together.")


if __name__=="__main__":
    main_result()
    resources()
    variability()
