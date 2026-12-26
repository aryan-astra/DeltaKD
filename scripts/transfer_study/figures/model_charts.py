"""Plot comparisons with the teacher, error counts and control changes."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.colors as mcolors

from chartstyle import (QUIET, INK, BLUE, PLUM, TEAL, ORANGE, MUTED, RULE, point, axis,
                        finish, sheet, bars, plt)
from figures.primary_charts import table, forest

TASKS = ["qqp","paws","redis","mqp","stsh","pit","opus"]
NAMES = ["QQP","PAWS","Redis","MQP","STS-H","PIT","Opusparcus"]
MODELS = ["low/aligned/64","low/score/64","live/delta20","live/ordered25",
          "ref/student","ref/teacher","ref/large","ref/nli"]
SHORT = ["DeltaKD-20","Scores only","Exported 20","Ordered 25",
         "Student","Teacher 1.7B","4B reference","NLI model"]


def task_matrix():
    metrics = table("metrics").set_index(["model","subset"])
    fig = sheet("Performance by source    /    Sentence pairs", "The same decision rule across seven datasets",
        "Balanced accuracy in percent. Each dataset gives equal weight to matches and nonmatches. Darker cells indicate higher accuracy.",
        size=(13.1,8.0))
    ax = fig.add_axes([.205,.187,.736,.522])
    mat = np.array([[100*metrics.at[(m,g),"balanced"] for g in TASKS] for m in MODELS])
    cmap = mcolors.LinearSegmentedColormap.from_list("grade",["#F2F5F7","#D3E6F9","#5898C4","#133F69"])
    low, high = min(40., np.floor(np.min(mat)/10)*10), max(90.,np.ceil(np.max(mat)/10)*10)
    ax.imshow(mat,cmap=cmap,aspect="auto",vmin=low,vmax=high)
    for i in range(len(MODELS)):
        for j in range(len(TASKS)):
            v = mat[i,j]
            ax.text(j,i,f"{v:.2f}",ha="center",va="center",size=11.6,
                    weight="bold" if i==0 else "regular",color="white" if (v-low)/(high-low)>.72 else INK)
    ax.set_xticks(range(7),NAMES)
    ax.set_yticks(range(len(MODELS)),SHORT)
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.tick_params(axis="both",pad=9)
    ax.xaxis.tick_top()
    for edge in ax.spines.values():
        edge.set_visible(False)
    ax.set_xticks(np.arange(.5,7),minor=True)
    ax.set_yticks(np.arange(.5,len(MODELS)),minor=True)
    ax.grid(which="minor",color="white",linewidth=1)
    ax.tick_params(which="minor",length=0)
    ax.axvline(2.5,c="white",lw=5)
    ax.text(1,-1.51,"Main sources",ha="center",color=BLUE,weight="bold",size=11)
    ax.text(4.5,-1.51,"Unseen sources",ha="center",color=BLUE,weight="bold",size=11)
    finish(fig,"datasets",
       "The first two rows average 32 fits at 64 labels per source. Exported 20 is the first DeltaKD-20 fit. Ordered 25 uses all training labels.",
       "Teacher rows use two complementary prompts with training-only offsets. The NLI baseline uses two directions and all training labels.")


def ties():
    t = table("teacher_comparison")
    t = t[(t.student=="live/delta20")&(t.reference=="ref/teacher")].set_index("dataset")
    fig = sheet("Deployment    /    Disagreements", "Where did the small model correct the teacher?",
        "A single exported student and the 1.7B teacher. Both models saw the same 17,806 pairs. Counts exclude cases where both were right or wrong.",
        size=(13.1,7.65))
    ax = fig.add_axes([.175,.207,.635,.508])
    axis(ax,direction="x",label="Pairs answered correctly by just one model")
    ax.axvline(0,c=INK,lw=.75)
    row = t.loc[TASKS]
    lost, won = row.reference_only.to_numpy(),row.student_only.to_numpy()
    m = max(max(lost),max(won))
    ax.set_xlim(-1.23*m,1.23*m)
    ax.set_ylim(6.53,-.53)
    ax.set_yticks(range(7),NAMES)
    ax.barh(range(7),-lost,color=ORANGE,height=.54)
    ax.barh(range(7),won,color=TEAL,height=.54)
    for i,(a,b) in enumerate(zip(lost,won)):
        ax.text(-a-.025*m,i,f"{int(a):,}",ha="right",va="center",color=ORANGE,size=10.9)
        ax.text(b+.025*m,i,f"{int(b):,}",ha="left",va="center",color=TEAL,size=10.9)
        ax.text(1.111,i,f"{int(b-a):+,}",ha="center",va="center",color=INK,weight="bold",
                transform=ax.get_yaxis_transform())
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v,_:f"{abs(int(v)):,}"))
    ax.axhline(2.5,color=RULE,lw=1.1)
    for x,n,c in [(.25,"Teacher only",ORANGE),(.75,"DeltaKD-20 only",TEAL),(1.111,"Net",INK)]:
        ax.text(x,1.06,n,ha="center",va="bottom",color=c,weight="bold",transform=ax.transAxes)
    finish(fig,"disagreements",
      "The student uses one prompt. The teacher subtracts training offsets from two complementary prompts. Neither system abstains.",
      "Counts reflect actual source sizes and class proportions. The upper three rows form the balanced main set. Individual sources are exploratory.")


def sources():
    frame = table("source_matrix").set_index(["prior","hidden"])
    rot = table("rotation_effects")
    rot = rot[rot.budget=="all"].set_index("control")
    effects = table("source_effects")
    effects = effects[(effects.low=="own")&(effects.high=="teacher")&(effects.budget=="all")]
    effects = effects.set_index("intervention")
    compare = pd.concat([effects,rot])
    fig = sheet("Diagnostics    /    Source swap and pairing", "Where did the useful training signal come from?",
       "The same 20-block student, training questions and label draws. We average over three budgets and 32 fits. The 4B prompt ends differently.")
    left = fig.add_axes([.107,.28,.305,.397])
    keys = ["own","teacher","large"]
    labels = ["0.6B","1.7B","4B"]
    val = np.array([[frame.at[(p,h),"main"] for h in keys] for p in keys])
    colors = mcolors.LinearSegmentedColormap.from_list("marks",["#ECF2F7","#B7DBD8","#407E86","#105466"])
    vmin,vmax = np.floor(val.min()),np.ceil(val.max())
    left.imshow(val,cmap=colors,vmin=vmin,vmax=vmax,aspect="auto")
    for i in range(3):
        for j in range(3):
            v=val[i,j]
            left.text(j,i,f"{v:.2f}",ha="center",va="center",weight="bold",size=13,
                      color="white" if (v-vmin)/(vmax-vmin)>.55 else INK)
    left.set_xticks(np.arange(3),labels)
    left.set_yticks(np.arange(3),labels)
    left.set_ylabel("Source of score prior")
    left.set_xlabel("Source of hidden features")
    left.set_title("Accuracy by source combination",loc="left",pad=16)
    left.tick_params(pad=8)
    left.spines["bottom"].set_visible(False)
    right = fig.add_axes([.666,.246,.253,.457])
    axis(right,"What changes accuracy?","x","Difference in points")
    forest(right,compare,[("joint","Replace both signals"),("hidden_at_low","Replace features only"),
                          ("prior_at_low","Replace scores only"),("spectrum","Real − rotated"),
                          ("restricted","Real − constrained")])
    finish(fig,"mechanism",
      "The first three contrasts replace the student’s own signals with 1.7B signals. The last two compare the real 1.7B pairing with rotations.",
      "Both rotations preserve the projected spectrum. The constrained one also preserves score associations. Intervals are exploratory 95% estimates.")


if __name__=="__main__":
    task_matrix()
    ties()
    sources()
