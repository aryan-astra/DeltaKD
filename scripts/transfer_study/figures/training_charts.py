"""Show five independent adapter seeds and the consequences of swapping two texts."""
import numpy as np
from matplotlib.ticker import PercentFormatter
from figures.primary_charts import table
from chartstyle import INK, QUIET, RULE, BLUE, TEAL, ORANGE, MUTED, PLUM, axis, sheet, finish, point


def adapters():
    fits = table("per_fit")
    a = fits[fits.subset=="main"].set_index(["model","fit"]).sort_index()
    methods = ["features","scores","shuffle","labels"]
    palettes = [BLUE,TEAL,PLUM,MUTED]
    labels = ["Features","Scores","Shuffled","Gold only"]
    fig = sheet("Weight updates    /    Five-seed replication",
        "Do the adapter results hold up across seeds?",
        "Each line joins models trained with the same random seed. These runs tune low-rank weights in the last ten blocks of the student.")
    left = fig.add_axes([.083,.233,.377,.47])
    axis(left,"Original answer scores","y","Accuracy on 12,288 pairs",True)
    vals = np.column_stack([a.loc["adapter/"+k+"/direct"].accuracy.to_numpy()*100 for k in methods])
    for v in vals:
        left.plot(range(4),v,color=MUTED,alpha=.6,lw=1)
    for j,color in enumerate(palettes):
        left.scatter(np.full(len(vals),j),vals[:,j],s=44,color=color,lw=.6,edgecolors="white",zorder=3)
        left.hlines(vals[:,j].mean(),j-.23,j+.23,lw=2.2,color=INK,zorder=4)
        left.text(j,vals[:,j].max()+.3,f"{vals[:,j].mean():.2f}%",ha="center",size=10.3,color=INK)
    left.set_ylim(vals.min()-.45,vals.max()+1.05)
    left.set_xticks(range(4),labels)
    left.set_xlim(-.45,3.45)
    right = fig.add_axes([.66,.233,.262,.47])
    axis(right,"Features minus scores","x","Accuracy difference in points")
    right.axvline(0,c=QUIET,lw=1)
    for i,key in enumerate(("direct","adj","matched","ordered")):
        diffs = (a.loc["adapter/features/"+key].accuracy.to_numpy() -
                 a.loc["adapter/scores/"+key].accuracy.to_numpy())*100
        right.scatter(diffs,i+np.linspace(-.1,.1,5),c=MUTED,s=40,edgecolors="white",lw=.6)
        right.scatter(diffs.mean(),i,c=BLUE,s=75,zorder=3,marker="D",edgecolors="white",lw=.5)
        v = diffs.mean()
        marker = point(v) if abs(v)>=.005 else f"{v:+.3f}".replace("-", "−")
        right.text(v,i-.255,marker,ha="center",weight="bold",size=10,color=BLUE,
                   bbox=dict(facecolor="white",lw=0,pad=.65))
    right.set_ylim(3.55,-.55)
    right.margins(x=.18)
    right.set_yticks(range(4),["Original","Centered","Shared 28-block","Shared 25-block"])
    finish(fig,"adapters",
           "Horizontal bars and blue diamonds mark means. Gray dots at right show individual paired differences for each readout.",
           "Checkpoints were selected using development accuracy. Only the original answer-score contrast belongs to the adjusted secondary family.")


def order():
    t = table("leaderboard").set_index("model")
    methods = ["one_order","ordinary","fake_order","ordered25","ordered28"]
    names = ["One order","Two orders","False pairs","True pairs, 25","True pairs, 28"]
    data = t.loc[["full/"+k for k in methods]]
    fig = sheet("Full training pool    /    Reversed text order", "Does the answer survive reversing the two texts?",
        "All 4,608 training labels. The 25-block classifiers differ in how they use the reversed order. The final row uses the full model.")
    for j,(field,title) in enumerate([("accuracy","Accuracy on the original order"),
                                     ("swap_change","Decisions that changed")]):
        ax = fig.add_axes([.162+.465*j,.235,.286,.47])
        axis(ax,title,"x","Share of main pairs", True)
        if j==0:
            ax.xaxis.set_major_formatter(PercentFormatter(xmax=100,decimals=1))
        val = data[field].astype(float).to_numpy()*100
        pad = max(.85,(val.max()-val.min())*.33)
        lo = max(0,val.min()-pad*.74)
        hi = min(100,val.max()+pad*1.35)
        ax.set_xlim(lo,hi)
        ax.set_ylim(4.54,-.54)
        ax.set_yticks(range(len(names)),names)
        for i,v in enumerate(val):
            color = [MUTED,QUIET,PLUM,BLUE,TEAL][i]
            ax.hlines(i,lo,v,color=RULE,lw=2)
            ax.scatter([v],[i],c=color,s=65,zorder=3)
            ax.text(v+(hi-lo)*.048,i,f"{v:.2f}%",va="center",color=color,weight="bold",size=10)
    finish(fig,"ordering",
           "True pairs penalize disagreement about the same two texts. False pairs use unrelated examples with the same label and source.",
           "A low change rate measures consistency. Two decisions can agree and still be wrong. The accuracy axis is expanded to show small differences.")


if __name__=="__main__":
    adapters()
    order()
