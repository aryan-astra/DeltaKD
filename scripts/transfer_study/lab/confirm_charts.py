"""Render study figures from the locked replication tables. No training or model selection."""
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import chartstyle as cs
from confirmation.common import REPORT, check, read

cs.DEST=REPORT
POOLS=("existing","pool_1")
POOLTITLES=("Original training pool","Fresh training pool")
PALETTE=(cs.BLUE,cs.TEAL)
DOTS=("o","D")


def load(name):
    return pd.read_csv(REPORT/(name+".csv"),dtype={"budget":str})


def pairs(fig,which,left,labels,ticks,limits,values,legend):
    """Two estimates per row with a separate number column for each series."""
    ax=fig.add_axes([left,.22,.815-left,.46])
    cs.axis(ax,label="Difference in accuracy   ·   percentage points")
    ax.axvline(0,color=cs.INK,lw=1.15,zorder=1)
    ax.set_xticks(ticks)
    ax.set_xlim(*limits)
    ax.set_ylim(-.55,len(labels)-.45)
    ys=np.arange(len(labels))[::-1]
    ax.set_yticks(ys,labels,fontsize=11.6)
    for y in ys[:-1]:
        ax.axhline(y-.5,color=cs.RULE,lw=.5,zorder=0,alpha=.65)
    for j,tag in enumerate(which):
        color=PALETTE[j]
        for i,y in enumerate(ys):
            point,lo,hi=values(tag,i)
            assert lo<=point<=hi and limits[0]<=lo and hi<=limits[1],(tag,labels[i],point,lo,hi)
            off=y+(.13 if j==0 else -.13)
            ax.hlines(off,lo,hi,color=color,lw=2.3)
            ax.scatter(point,off,s=63,color=color,edgecolors="white",lw=.9,marker=DOTS[j],zorder=3)
            ax.text(1.095+.115*j,y,cs.point(point),ha="right",va="center",weight="bold",color=color,
                    transform=ax.get_yaxis_transform(),size=11)
        ax.text(1.095+.115*j,1.042,legend[j][1],ha="right",color=color,weight="bold",
                transform=ax.transAxes,size=10.3)
    handles=[Line2D([0],[0],color=c,lw=2,marker=m,markersize=7) for c,m in zip(PALETTE,DOTS)]
    fig.legend(handles,[s[0] for s in legend],loc="upper left",ncol=2,bbox_to_anchor=(.042,.802))


def source():
    effects=load("effects")
    fig=cs.sheet("Confirmation   /   Teacher signals","Feature alignment helped most consistently on QQP",
        "Each dot compares the same student trained with hidden features and with teacher scores alone. Positive values favor features.")
    def entry(pool,i):
        source=("qqp","paws","redis","macro")[i]
        reverse=source=="redis"
        a,b=("score","aligned") if reverse else ("aligned","score")
        row=effects[(effects.pool==pool)&(effects.left==a)&(effects.right==b)&
            (effects.source==source)&(effects.budget=="all")].squeeze()
        return (-row.difference,-row.crossed_adj_hi,-row.crossed_adj_lo) if reverse else (
                row.difference,row.crossed_adj_lo,row.crossed_adj_hi)
    pairs(fig,POOLS,.215,["QQP questions","PAWS sentences","Redis paraphrases","Equal average"],
          [-1,0,1,2,3],(-1.85,3.1),entry,list(zip(POOLTITLES,("Original","Fresh"))))
    cs.finish(fig,"signal_comparison",
        "Both pools use the same 34,816 test pairs. Each estimate averages 32 paired fits at each of three label budgets.",
        "Lines show 97.5% crossed intervals. We expected a loss on Redis. That part of the prediction failed. PAWS and mean are descriptive.")


def adaptive():
    d=load("planned")
    d=d[d.question=="improvement"].set_index(["pool","right"])
    fig=cs.sheet("Confirmation   /   Adaptive rule","Weighting by teacher accuracy did not beat simple blends",
        "The adaptive rule puts more weight on answer scores where the teacher is most accurate. Positive values favor that rule.",(13.6,8.1))
    keys=("aligned","third","half","score","score_matched","scores_adaptive")
    labels=["DeltaKD-20","Fixed ⅓ scores","Fixed ½ scores","Tuned scores","Matched scores","Adaptive scores only"]
    def entry(pool,i):
        row=d.loc[(pool,keys[i])]
        return row.difference,row.crossed_adj_lo,row.crossed_adj_hi
    pairs(fig,POOLS,.223,labels,[-.5,0,.5,1,1.5,2],(-.72,2.45),entry,
          list(zip(POOLTITLES,("Original","Fresh"))))
    cs.finish(fig,"adaptive_test",
        "The rule had to beat all six comparisons in both pools. It fell behind the one-third blend in each.",
        "Lines show 97.5% crossed intervals. Fit labels, hidden representations and teacher responses were fixed before grading.")


def teacher():
    d=load("bands")
    t=d[(d.origin=="sensitivity")&(d.right=="teacher_calibrated")&
        (d.budget=="all")&(~d.exported)].set_index(["pool","source"])
    fig=cs.sheet("Follow-up   /   Same training labels","The smaller model gained on questions and lost on Redis",
        "DeltaKD-20 versus a teacher calibrated on the same labels. Positive values favor the student. Sources have equal weight.",(13.3,7.6))
    def entry(pool,i):
        row=t.loc[(pool,("qqp","paws","redis","macro")[i])]
        return row.difference,row.crossed_lo,row.crossed_hi
    extent=max(abs(t.crossed_lo.min()),t.crossed_hi.max())+.3
    pairs(fig,POOLS,.217,["QQP questions","PAWS sentences","Redis paraphrases","Equal average"],
          [-4,-2,0,2,4],(-extent,extent),entry,list(zip(POOLTITLES,("Original","Fresh"))))
    cs.finish(fig,"student_teacher",
        "Exploratory simultaneous bands cover a family of 714 contrasts, including repeated checks. The test panel is shared across pools.",
        "These comparisons average 16, 64 and 256 labels per source. Individual budgets can differ. There is no clear overall winner.")


def labels():
    a=load("accuracy")
    a=a[a.pool=="pool_1"].set_index(["method","budget"])
    fig=cs.sheet("Confirmation   /   Label efficiency","The student learned with fewer labeled examples",
        "Fresh training pool. Each dot is a mean of 32 separate fits. The horizontal axes count all labels used in a fit across three sources.",
        (13.4,7.7))
    methods=["aligned","score","gold","teacher_calibrated"]
    names=["DeltaKD-20","Tuned scores","Labels only","Teacher with equal labels"]
    colors=[cs.BLUE,cs.TEAL,cs.ORANGE,cs.PLUM]
    symbols=["o","s","^","D"]
    handles=[]
    for j,(title,keys,limits,ticks) in enumerate([
        ("All four learning rules",range(4),(60,84),range(60,85,5)),
        ("Closer view of the two students",[0,1],(77.25,82.2),range(78,83))]):
        ax=fig.add_axes([.106+j*.474,.206,.352,.427])
        cs.axis(ax,title,direction="y",percent=True)
        ax.set_ylim(*limits)
        ax.set_yticks(ticks)
        ax.set_xticks([0,1,2],["48","192","768"])
        ax.set_xlabel("Labels per fit")
        ax.set_xlim(-.24,2.24)
        for i in keys:
            vals=[a.at[(methods[i],n),"macro"] for n in ("16","64","256")]
            line=ax.plot(range(3),vals,lw=2.25,color=colors[i],marker=symbols[i],
                         ms=8,mec="white",mew=1.,zorder=8-i)
            if j==0:
                handles.append(line[0])
            if j==1 or i==2:
                for x,y in enumerate(vals):
                    ax.annotate(f"{y:.2f}%",(x,y),xytext=(-6 if i==0 else 9,12 if i==0 else -18),
                           color=colors[i],weight="bold",ha="center",size=10.6,textcoords="offset points",
                           bbox=dict(fc="white",ec="none",pad=.34),zorder=12)
    fig.legend(handles,names,ncol=4,bbox_to_anchor=(.044,.799),loc="upper left",columnspacing=2.5)
    cs.finish(fig,"label_efficiency",
        "DeltaKD-20 with 192 labels reached 80.08%. Training only on 768 labels reached 76.95%. The difference was 3.14 points.",
        "Each transfer rule also used teacher outputs for 4,608 pairs. Development labels and balanced sampling are additional resources.")


def exported():
    a=load("accuracy")
    b=load("deployment")
    a=a[(a.pool=="pool_1")&(a.budget=="64")].set_index("method")
    b=b[b.pool=="pool_1"].set_index(["method","domain"])
    fig=cs.sheet("Deployment   /   One selected fit","Knowing the data source changed the student’s accuracy",
        "One preassigned fit with 192 labels. Source-specific normalization and the pooled fallback were both fixed before scoring.",
        (13.2,7.4))
    ax=fig.add_axes([.235,.219,.668,.458])
    cs.axis(ax,percent=True,label="Equal-weight accuracy on the new panel")
    ax.set_yticks([3,2,1,0],["DeltaKD-20","Tuned scores","Adaptive rule","Fixed ⅓ scores"])
    ax.set_xlim(75.25,81.15)
    ax.set_xticks(range(76,82))
    ax.set_ylim(-.55,3.55)
    handles=[]
    for i,k in enumerate(("aligned","score","adaptive","third")):
        y=3-i
        x=[b.at[(k,"other"),"macro"],b.at[(k,"known"),"macro"],a.at[k,"macro"]]
        ax.hlines(y,x[0],x[1],color=cs.MUTED,lw=2.0,zorder=1)
        for j,(value,color,mark) in enumerate(zip(x,[cs.ORANGE,cs.BLUE,cs.PLUM],["s","o","D"])):
            h=ax.scatter(value,y,s=85,marker=mark,color=color,zorder=3,edgecolor="white",lw=1)
            if i==0:
                handles.append(h)
            if j==0:
                dx,dy,ha=-9,-4,"right"
            else:
                dx,dy,ha=0,10 if j==1 else -18,"center"
            ax.annotate(f"{value:.2f}",(value,y),xytext=(dx,dy),textcoords="offset points",
                        color=color,size=10.5,weight="bold",ha=ha)
    fig.legend(handles,["Export, pooled fallback","Export, known source","32-fit average, known source"],
               loc="upper left",ncol=3,bbox_to_anchor=(.042,.802))
    cs.finish(fig,"deployment",
        "For the exported aligned model, source information changed 3,372 of 34,816 decisions. Accuracy fell from 79.08% to 76.02% without it.",
        "Only the readout changes. The same held-out features are used in both modes. These are descriptive results on known data families.")


if __name__=="__main__":
    check(read(REPORT/"decisions.json")["outputs"])
    check(read(REPORT/"bands.json")["files"])
    source()
    adaptive()
    teacher()
    labels()
    exported()
