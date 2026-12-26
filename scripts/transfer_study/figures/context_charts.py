"""Display exploratory contrasts with identical label sets and simultaneous uncertainty."""
import numpy as np
from matplotlib.ticker import PercentFormatter
from chartstyle import INK, QUIET, RULE, TEAL, BLUE, ORANGE, PLUM, MUTED, axis, finish, sheet, bars, point
from figures.primary_charts import table

COLS = ("qqp","paws","redis","main")
TITLE = ("QQP","PAWS","Redis","All three")


def differences():
    data=table("context_effects")
    data=data[(data.left=="aligned") & (data.budget=="all")].set_index(["right","subset"])
    fig=sheet("Follow-up    /    Hidden features against scores",
        "The effect of hidden features depends on the dataset",
        "Differences in accuracy, in percentage points. Each estimate averages the three budgets and 32 matched training draws.")
    for i,(arm,label) in enumerate([("score","Against tuned scores"),("score_matched","Against matched scores")]):
        ax=fig.add_axes([.119+.46*i,.231,.337,.471])
        axis(ax,label,"x","DeltaKD-20 minus score transfer")
        ax.axvline(0,color=INK,lw=.9)
        ax.axhline(2.5,color=RULE,lw=.8)
        for j,k in enumerate(COLS):
            r=data.loc[(arm,k)]
            lo,hi=r.crossed_family_lo,r.crossed_family_hi
            color=TEAL if lo>0 else ORANGE if hi<0 else QUIET
            bars(ax,j,r.difference,lo,hi,color)
            ax.text(r.difference,j-.22,point(r.difference),ha="center",color=color,weight="bold",
                    size=10.7,bbox=dict(facecolor="white",lw=0,pad=.6))
        ax.set_yticks(range(4),TITLE)
        ax.get_yticklabels()[-1].set_fontweight("bold")
        ax.set_ylim(3.55,-.62)
        ax.set_xlim(-3.6,3.6)
        ax.set_xticks(np.arange(-3,4))
    finish(fig,"source_contrast",
        "Intervals account for all 176 follow-up comparisons and include variation in examples and label draws. The analysis followed the main results.",
        "Points to the right favor DeltaKD-20. Each source contributes 4,096 pairs. Training includes all three sources. The main score averages them equally.")


def matched():
    values=table("context_estimates").set_index(["model","budget","subset"])
    fig=sheet("Follow-up    /    Equal labels",
        "How does the student compare with its teacher?",
        "The student and each reference use exactly the same labeled pairs. Values average 32 training draws at 64 labels per source.")
    names=["DeltaKD-20","Teacher 1.7B","4B reference","NLI reference"]
    keys=["aligned","teacher","large","nli"]
    colors=[BLUE,TEAL,PLUM,QUIET]
    left=fig.add_axes([.18,.229,.27,.475])
    axis(left,"Main accuracy","x","12,288 pairs",True)
    for j,k in enumerate(keys):
        v=values.at[(k,"64","main"),"accuracy"]
        left.barh(j,v,color=colors[j],height=.455)
        left.text(v+2,j,f"{v:.2f}%",va="center",ha="left",color=INK,weight="bold",fontsize=10)
    left.set_xlim(0,103)
    left.set_ylim(3.59,-.59)
    left.set_yticks(np.arange(4),names)
    left.get_yticklabels()[0].set_fontweight("bold")
    right=fig.add_axes([.629,.229,.307,.475])
    axis(right,"DeltaKD-20 minus its teacher","x","Difference in points")
    right.axvline(0,color=INK,lw=.9)
    right.axhline(2.5,color=RULE,lw=.8)
    df=table("context_effects")
    select=df[(df.left=="aligned")&(df.right=="teacher")&(df.budget=="64")].set_index("subset")
    lo_,hi_=0.,0.
    for i,k in enumerate(COLS):
        row=select.loc[k]
        lo,hi=row.crossed_family_lo,row.crossed_family_hi
        c=TEAL if lo>0 else ORANGE if hi<0 else QUIET
        bars(right,i,row.difference,lo,hi,c)
        right.text(row.difference,i-.215,point(row.difference),ha="center",size=10.5,color=c,
                   weight="bold",bbox=dict(facecolor="white",lw=0,pad=.6))
        lo_,hi_=min(lo_,lo),max(hi_,hi)
    right.set_ylim(3.59,-.59)
    right.set_xlim(lo_-1.,hi_+1.)
    right.set_yticks(range(4),TITLE)
    right.get_yticklabels()[-1].set_fontweight("bold")
    finish(fig,"equal_labels",
       "Teachers combine two prompts. The NLI reference uses both text directions. DeltaKD-20 uses one prompt. Pretraining and inference costs differ.",
       "The right panel uses simultaneous 95% intervals across the exploratory family, resampling example and training-draw variation together.")


if __name__=="__main__":
    differences()
    matched()
