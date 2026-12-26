"""Reproduce the paired test summary from the two independently scored rounds."""
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from features import OUT


def read(name):
    with (OUT/name).open() as f:
        return list(csv.DictReader(f))


def main():
    base={(r['group'],r['method']):float(r['accuracy'])*100 for r in read('results.csv')}
    results={(r['mode'],r['group'],r['method']):100*float(r['accuracy'])
             for r in read('confirm_results.csv')}
    diffs={r['group']:r for r in read('confirm_deltas.csv')
           if r['mode']=='fixed' and r['method']=='task_rule' and r['control']=='old'}
    ink='#122f44'
    faint='#526779'
    green='#007664'
    other='#956116'
    blue='#355a95'
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,
                         'text.color':ink,'xtick.color':faint,'ytick.color':ink})
    fig=plt.figure(figsize=(13,8.4))
    def note(x,y,msg,sz=11,weight='normal',c=ink):
        fig.text(x,y,msg,fontsize=sz,fontweight=weight,color=c,va='center')
    note(.044,.947,'DeltaKD   /   Paired instructions',13,'bold',green)
    note(.044,.883,'Choosing the student features by task improved accuracy',21,'bold')
    note(.044,.828,'Confirmation on 1,920 fresh, balanced examples. Each source contributed 320. Scores average 20 training draws.',11,c=faint)
    note(.044,.745,'Accuracy on the confirmation set',14,'bold')
    note(.545,.745,'Change from the previous method',14,'bold')
    left=fig.add_axes([.195,.343,.266,.352])
    right=fig.add_axes([.635,.343,.298,.352])
    for ax in [left,right]:
        ax.set_axisbelow(True)
        ax.grid(axis='x',color='#e4ebee',lw=.9)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0,pad=8)
    left.set_xlim(64,89)
    left.set_ylim(-.55,5.7)
    left.xaxis.set_major_formatter(PercentFormatter(100,0))
    entries=[('fixed','teacher_margin','Larger model',ink),
             ('fixed','task_rule','Task-specific student',green),
             ('fixed','matched_score','Score-only student',blue),
             ('fixed','old','Previous student',faint),
             ('fixed','student_margin','Direct student',faint)]
    for i,(mode,method,label,color) in enumerate(entries):
        val=results[mode,'all',method]
        y=5-i*1.19
        left.plot([64,val],[y,y],lw=2.4,c=color)
        left.scatter([val],[y],s=78,c=color,zorder=3)
        left.text(val+.8,y,f'{val:.2f}%',va='center',c=color,weight='bold')
    left.set_yticks([5-i*1.19 for i in range(5)],[x[2] for x in entries])
    left.set_xticks([65,70,75,80,85])
    left.set_xlabel('Accuracy with fixed cutoffs',labelpad=10,color=faint)
    groups=['all','qqp','paws','redis','amazon','yelp','dynasent']
    right.axvline(0,color=faint,lw=1.25)
    low=min(100*float(r['low']) for r in diffs.values())
    high=max(100*float(r['high']) for r in diffs.values())
    right.set_xlim(min(-11,low-1),max(30,high+8))
    right.set_ylim(-.6,6.7)
    for i,group in enumerate(groups):
        y=6-i
        v,lo,hi=[float(diffs[group][f])*100 for f in ('delta','low','high')]
        c=green if not i else ink if i<4 else faint
        right.plot([lo,hi],[y,y],lw=2.6,c=c)
        right.scatter([v],[y],s=70 if i==0 else 43,color=c,zorder=3)
        right.text(hi+.75,y,f'{v:+.2f}' if v else '0.00',va='center',c=c,
                   weight='bold' if i==0 else 'normal',fontsize=10)
    right.set_yticks(range(6,-1,-1),['Overall','Quora','PAWS','Redis','Amazon','Yelp','DynaSent'])
    right.set_xticks([-10,-5,0,5,10,15,20,25])
    right.set_xlabel('Percentage points with paired 95% intervals',color=faint,labelpad=10)
    note(.044,.195,'With extra calibration data',12,'bold',other)
    note(.044,.151,f"Feature blend  {results['centered','all','blend']:.2f}%     /     Score blend  {results['centered','all','score_blend']:.2f}%     /     Larger model  {results['centered','all','teacher_margin']:.2f}%     •     128 separate examples per source",11)
    note(.044,.088,f"First sample, one rule for both tasks      {base['all','proposed']:.2f}% vs {base['all','old']:.2f}%. This led to the task-specific rule tested above.",10,c=faint)
    note(.044,.052,"Two prompts per item. Sentiment keeps the previous method. Source comparisons are exploratory. Both Qwen3 backbones stayed frozen.",10,c=faint)
    fig.savefig('results.png',dpi=165)
    plt.close(fig)


if __name__=='__main__':
    main()
