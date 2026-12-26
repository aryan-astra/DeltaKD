"""Make the public summary figure using only the validation tables and timings."""
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from fit3 import RUN, js


def main():
    with (RUN/'validation.csv').open() as f:
        results = {(r['group'],r['method']):100*float(r['accuracy']) for r in csv.DictReader(f)}
    with (RUN/'differences.csv').open() as f:
        comparison = next(r for r in csv.DictReader(f) if r['group']=='all'
                          and r['method']=='one_score' and r['control']=='two_score')
    speed = js(RUN/'timing.json')
    replay = js(RUN/'live_check.json')['all']
    ink = '#153248'
    muted = '#476175'
    dark = '#005f57'
    blue = '#466598'
    grid = '#d7e2e8'
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':11,'text.color':ink,
                         'xtick.color':muted, 'ytick.color':ink})
    fig = plt.figure(figsize=(13.5,8.4))
    def label(x,y,s,size=11,c=ink,bold=False):
        fig.text(x,y,s,fontsize=size,color=c,weight='bold' if bold else 'normal',va='center')
    label(.048,.944,'DeltaKD    /    Qwen3-0.6B student    •    Qwen3-1.7B teacher',12,dark,True)
    label(.048,.875,'One prompt kept accuracy within the two-point target',21,ink,True)
    label(.048,.818,'2,400 previously unseen pairs    /    800 each from Quora, PAWS and Redis    /    50% same meaning per source',11,muted)
    label(.048,.733,'Accuracy on the reserved sample',14,ink,True)
    label(.602,.733,'Time for 192 pairs on one T4',14,ink,True)
    ax = fig.add_axes([.220,.402,.318,.277])
    timing = fig.add_axes([.685,.45,.246,.215])
    for a in (ax,timing):
        a.set_axisbelow(True)
        a.grid(axis='x',color=grid)
        a.tick_params(length=0,pad=9)
        for spine in a.spines.values():
            spine.set_visible(False)
    methods = [('teacher','Teacher, two prompts',ink),
               ('one_score','One-prompt transfer',dark),('two_score','Two-prompt transfer',blue),
               ('two_feature_blend','Feature correction',muted),
               ('two_previous_blend','Earlier feature blend',muted),
               ('one_direct','Student alone',muted)]
    ax.set_xlim(60,79)
    ax.set_ylim(-.6,5.6)
    ax.set_xticks([60,65,70,75])
    ax.xaxis.set_major_formatter(PercentFormatter(100,0))
    ax.set_yticks(range(5,-1,-1),[r[1] for r in methods])
    for i,(k,_,c) in enumerate(methods):
        v = results['all',k]
        ax.scatter([v],[5-i],s=74,c=c,zorder=3)
        ax.text(v+.65,5-i,f'{v:.2f}%',color=c,va='center',weight='bold')
    timing.set_xlim(0,3.2)
    timing.set_ylim(-.56,1.56)
    timing.set_yticks([1,0],['One prompt','Two prompts'])
    timing.set_xticks([0,1,2,3],['0 s','1 s','2 s','3 s'])
    for y,mode,c in [(1,'one',dark),(0,'two',blue)]:
        t = speed[mode]['median']
        timing.barh(y,t,height=.45,color=c)
        timing.text(t+.09,y,f'{t:.2f} s',va='center',color=c,weight='bold')
    label(.602,.361,f"{speed['speedup']:.2f}× faster in this batched test",13,dark,True)
    label(.602,.318,'Median of six warm runs, model loading excluded.',10,muted)
    d,lo,hi = [100*float(comparison[k]) for k in ('delta','low','high')]
    label(.048,.272,'One prompt versus two',13,ink,True)
    label(.048,.221,f'Accuracy difference of {d:+.2f} points, with a paired 95% interval from {lo:+.2f} to {hi:+.2f}. The interval includes zero.',11)
    label(.048,.171,'Both transfers use frozen student features and teacher answer scores from 384 extra adaptation pairs. The teacher runs offline.',10,muted)
    one,two = (replay[mode] for mode in ('one','two'))
    label(.048,.109,f"Export check on the same pairs    /    One prompt {100*one['accuracy']:.2f}%    /    Two prompts {100*two['accuracy']:.2f}%    /    Chart above uses locked predictions.",10,muted)
    label(.048,.064,'This test measures short English paraphrase decisions. It does not measure free-form responses or overall language ability.',10,muted)
    fig.savefig('validation.png',dpi=150)
    plt.close(fig)


if __name__=='__main__':
    main()
