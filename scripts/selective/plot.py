"""Render the locked tests and the separate paired-reply check on Colab."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from verify import read,OUT

NAVY='#14283b'
INK='#334b5f'
MUTE='#495e70'
BLUE='#125b96'
TEAL='#00715e'
LIGHT='#e2e8ec'


def main():
    plt.rcParams.update({'font.family':'DejaVu Sans','text.color':NAVY,'font.size':11})
    fig=plt.figure(figsize=(13,9.6),facecolor='white')
    put=fig.text
    def rule(y):
        fig.add_artist(Line2D([.048,.95],[y,y],lw=1.0,color=LIGHT,transform=fig.transFigure))
    put(.048,.94,'DeltaKD   /   What did the larger model add?',fontsize=21,weight='bold')
    put(.048,.9,'Qwen3-1.7B teacher   ·   Qwen3-0.6B student   ·   Google Colab T4',color=MUTE)
    rule(.87)
    put(.048,.822,'1    Selective fine-tuning',size=15,weight='bold')
    put(.048,.785,'Both first words correct, with each instruction answered separately. Average of three training runs.',color=INK)
    metric=read('metrics.csv')
    def value(part,k):
        r,=[r for r in metric if r['split']==part and r['method']==k and r['mode']=='raw' and r['task']=='all']
        return float(r['both'])*100
    labels=[('labels','Answer keys only'),('dense','Teacher on every example'),
            ('gate_only','Selective teacher scores'),('hybrid','Selective teacher features'),('self_only','Self-distillation only')]
    for x,t in [(.06,'Training method'),(.507,'New wording  ·  1,024'),(.735,'New datasets  ·  1,008')]:
        put(x,.734,t,size=10.7,color=MUTE,weight='bold')
    rule(.718)
    for i,(k,label) in enumerate(labels):
        y=.685-i*.038
        kwargs=dict(color=BLUE if k=='hybrid' else NAVY,weight='bold' if k=='hybrid' else 'normal')
        put(.06,y,label,**kwargs)
        for a,part in enumerate(('test','transfer')):
            put(.64+a*.237,y,f'{value(part,k):.2f}%',ha='right',**kwargs)
    rule(.503)
    put(.048,.457,'2    Learning with 32 labeled examples per task',size=15,weight='bold')
    put(.048,.421,'A separate test uses two opposite prompts to make one decision. The teacher is absent at prediction time.',color=INK)
    put(.048,.367,'Accuracy on 3,072 fresh examples',size=11.5,weight='bold')
    scores={r['method']:100*float(r['accuracy']) for r in read('replication.csv')
            if r['mode']=='frozen' and r['group']=='all'}
    for i,(k,name) in enumerate([('student','Student with answer keys'),('self','Student with its own features'),
                                 ('aligned','Aligned teacher features'),('teacher_margin','Teacher answer scores')]):
        y=.316-i*.044
        c=TEAL if k=='aligned' else INK
        put(.049,y,name,color=c)
        put(.401,y,f'{scores[k]:.2f}%',color=c,weight='bold',ha='right')
    ax=fig.add_axes([.615,.163,.295,.183])
    for edge in ax.spines.values():
        edge.set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis='x',color=LIGHT)
    ax.axvline(0,lw=1.1,color=INK)
    ax.tick_params(axis='both',length=0,pad=7,labelsize=10,colors=MUTE)
    put(.46,.367,'Gain from aligned features, percentage points',size=11.5,weight='bold')
    d={r['control']:r for r in read('sensitivity.csv') if r['model']=='fixed'}
    for j,k in enumerate(['student','self','margin','teacher_margin']):
        y=3-j
        v,lo,hi=[float(d[k][a])*100 for a in ('difference','low','high')]
        c=TEAL if lo>0 else MUTE
        ax.errorbar(v,y,xerr=[[v-lo],[hi-v]],fmt='o',color=c,capsize=4,ms=6,lw=2)
        ax.text(hi+.11,y,f'{v:+.2f}',va='center',weight='bold',size=10,color=c)
    ax.set_xlim(-1.25,3.35)
    ax.set_xticks([-1,0,1,2,3])
    ax.set_ylim(-.5,3.5)
    ax.set_yticks([3,2,1,0],['vs. answer keys','vs. own features','vs. student scores','vs. teacher scores'])
    rule(.109)
    put(.048,.071,'Lines show 95% intervals from resampling examples and 20 label subsets. Intervals crossing zero leave the advantage uncertain.',size=10,color=MUTE)
    put(.048,.04,'The aligned method scored 91.38% on reviews and 53.41% on question or sentence pairs. All sets are balanced, filtered subsets.',size=10,color=MUTE)
    fig.savefig(OUT/'results.png',dpi=135)
    plt.close(fig)


if __name__=='__main__':
    main()
