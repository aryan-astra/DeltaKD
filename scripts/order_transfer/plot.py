"""Draw the primary result and paired sensitivity checks from exported data."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from data import ROOT
from verify import read

INK='#14293a'
MUTED='#43596c'
BLUE='#2266ab'
GREEN='#007866'
PALE='#dbe4ea'


def panel(ax):
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(axis='both',length=0,pad=8,colors=MUTED,labelsize=10)
    ax.grid(axis='x',color='#e6ebee',lw=.85)
    ax.set_axisbelow(True)


def main():
    plt.rcParams.update({'text.color':INK,'font.family':'DejaVu Sans','font.size':11})
    fig=plt.figure(figsize=(13,8.5),facecolor='white')
    put=fig.text
    put(.045,.944,'DeltaKD   /   Answer-order reliability',fontsize=21,weight='bold')
    put(.045,.90,'Qwen3-0.6B   ·   One model call per answer   ·   Four cyclic presentations of every question',color=MUTED)
    put(.045,.83,'01    Original teacher test',fontsize=14,weight='bold')
    put(.045,.79,'3,347 training questions and 3,504 held-out ARC questions',color=MUTED,fontsize=10.5)
    scores={r['method']:r for r in read('scores.csv') if r['cohort']=='arc'}
    styles=[('centered','Position correction','#697d91'),('aligned','Teacher features',BLUE),
            ('labels','Answer keys',GREEN)]
    for i,(key,label) in enumerate([('accuracy','Average accuracy'),('robust','Correct in all four orders')]):
        ax=fig.add_axes([.198+.467*i,.59,.28,.139])
        panel(ax)
        ax.set_title(label,loc='left',fontsize=11,weight='bold',pad=8)
        for j,(name,_,col) in enumerate(styles):
            v=100*float(scores[name][key])
            ax.barh(2-j,v,height=.55,color=col)
            ax.text(v+1.1,2-j,f'{v:.2f}%',va='center',fontsize=10,weight='bold')
        ax.set_yticks([2,1,0],[s[1] for s in styles])
        ax.set_xlim(0,88)
        ax.set_xticks([0,20,40,60,80])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:g}%'))
    put(.045,.475,'02    Can the small model learn from its own answers?',fontsize=14,weight='bold')
    put(.045,.437,'Average of five 512-question training samples. Values show the small model’s gain in percentage points.',color=MUTED,fontsize=10.5)
    for i,(file,method,control,key,title,lims,marks) in enumerate([
        ('matched_ci.csv','self_scores','aligned','accuracy','Accuracy vs. teacher features',(-.94,1.55),[-.5,0,.5,1]),
        ('calibration_ci.csv','self_target','affine_target','robust','All four correct vs. letter scores alone',(-1.1,11),[0,2,4,6,8])]):
        ax=fig.add_axes([.195+.425*i,.229,.319,.129])
        panel(ax)
        ax.set_title(title,loc='left',fontsize=10.7,weight='bold',pad=12)
        ax.axvline(0,lw=1.15,color='#5f7080')
        rows=[r for r in read(file) if r['method']==method and r['control']==control
              and r['metric']==key and r.get('grid','best')=='best']
        for j,split in enumerate(['test','replica','story']):
            r,=[r for r in rows if r['split']==split]
            v,lo,hi=[100*float(r[k]) for k in ['difference','low','high']]
            col=GREEN if lo>0 else MUTED
            ax.errorbar(v,2-j,xerr=[[v-lo],[hi-v]],fmt='o',color=col,capsize=4,ms=7,lw=2)
            ax.text(hi+(lims[1]-lims[0])*.039,2-j,f'{v:+.2f}',va='center',fontsize=10,weight='bold')
        ax.set_xlim(*lims)
        ax.set_ylim(-.48,2.48)
        ax.set_xticks(marks)
        ax.set_yticks([2,1,0],['Science  ·  4,993','MMLU  ·  1,558','HellaSwag  ·  1,536'] if not i else ['','',''])
    put(.045,.133,'Lines show paired 95% intervals from 10,000 question resamples. Intervals crossing zero leave the advantage uncertain.',fontsize=10,color=MUTED)
    put(.045,.094,'Left   All methods use the same validation questions for tuning. Right   Both methods also use other unlabeled questions',fontsize=10,color=MUTED)
    put(.045,.067,'from the same task for calibration. Intervals hold training draws and calibration fixed. These follow-up tests are exploratory.',fontsize=10,color=MUTED)
    fig.savefig(ROOT/'results.png',dpi=150)
    plt.close(fig)


if __name__=='__main__':
    main()
