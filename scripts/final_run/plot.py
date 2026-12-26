"""Diagnostic figure from the final locked record. No additional selection."""
import csv
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from fetch import ROOT
from prefix import read


def table(name):
    with (ROOT/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


def main():
    data={(r['group'],r['model']):r for r in table('classification')}
    tests={(r['model'],r['control']):r for r in table('contrasts') if r['group']=='core'}
    chosen=read(ROOT/'selection.json')['winner']
    ink='#163349'
    muted='#526877'
    highlight='#086757'
    other='#395c96'
    rows=[('teacher','Larger teacher'),('previous','Previous student'),
          ('frozen_labels','Frozen + labels'),('frozen_scores','Frozen + scores'),
          ('labels','Adapters · labels'),('scores','Adapters · scores'),
          ('features','Adapters · features'),('shuffle','Shuffled control')]
    labels=dict(rows)
    plt.rcParams.update({'font.size':11,'text.color':ink,'xtick.color':muted,'ytick.color':ink})
    fig=plt.figure(figsize=(14.4,8.5))
    def text(x,y,msg,pt=11,color=ink,weight='normal'):
        fig.text(x,y,msg,va='center',fontsize=pt,color=color,weight=weight)
    text(.046,.948,'DeltaKD    /    Final controlled comparison',13,highlight,'bold')
    text(.046,.876,'Does matching the teacher’s internal features help?',22,ink,'bold')
    text(.046,.814,'Qwen3-1.7B teacher and Qwen3-0.6B student    •    4,608 training pairs    •    768 development pairs    •    One training seed',11,muted)
    text(.046,.733,'Accuracy on 2,400 fresh pairs',14,ink,'bold')
    text(.566,.733,'Accuracy by source',14,ink,'bold')
    ax=fig.add_axes([.184,.289,.325,.376])
    ax.grid(axis='x',color='#e4e9ec')
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=8)
    for s in ax.spines.values():
        s.set_visible(False)
    values=np.array([100*float(data['core',k]['accuracy']) for k,_ in rows])
    left=5*np.floor((min(values)-2)/5)
    right=5*np.ceil((max(values)+2)/5)
    ax.set_xlim(left,right+(right-left)*.18)
    ax.set_xticks(np.arange(left,right+1,5))
    ax.xaxis.set_major_formatter(PercentFormatter(100,0))
    ax.set_yticks(range(7,-1,-1),[v for _,v in rows])
    ax.set_ylim(-.5,7.5)
    cols=['qqp','paws','redis','parade']
    for j,title in enumerate(['Quora','PAWS','Redis','PARADE*']):
        x=.58+j*.109
        text(x,.693,title,11,muted,'bold')
    for i,(k,name) in enumerate(rows):
        y=.289+.376*(7.5-i)/8
        color=highlight if k==chosen else other if k=='features' else ink
        ax.scatter([values[i]],[7-i],s=70,color=color,zorder=4)
        ax.annotate(f'{values[i]:.2f}%',(values[i],7-i),xytext=(9,0),
                    textcoords='offset points',color=color,va='center',weight='bold')
        if k==chosen:
            ax.get_yticklabels()[i].set_color(highlight)
            ax.get_yticklabels()[i].set_fontweight('bold')
            fig.add_artist(plt.Rectangle((.561,y-.021),.418,.042,
                           transform=fig.transFigure,color='#e3f3ef',zorder=-1))
        for j,g in enumerate(cols):
            text(.58+j*.109,y,f"{100*float(data[g,k]['accuracy']):.2f}%",11,color,
                 'bold' if k==chosen else 'normal')
    r=tests['features','scores']
    a,b,c=[100*float(r[k]) for k in ('gain','low','high')]
    text(.046,.190,f'Feature alignment versus teacher scores     {a:+.2f} points     /     paired 95% interval from {b:+.2f} to {c:+.2f}',13,ink,'bold')
    text(.046,.132,f"Green marks the adapter selected on development data. Its exported version scored {100*float(data['core','export']['accuracy']):.2f}% on the full student.",11,highlight)
    text(.046,.080,f"* PARADE is a separate transfer test on {int(data['parade','teacher']['n']):,} definition pairs. The main test averages 800 balanced examples each from Quora, PAWS and Redis.",10,muted)
    text(.046,.043,'Frozen heads and adapters use the same 4,608 training pairs. The previous student had a smaller training budget. All student methods use one prompt.',10,muted)
    fig.savefig('comparison.png',dpi=145)
    plt.close(fig)


if __name__=='__main__':
    main()
