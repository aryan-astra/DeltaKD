"""Check ranking quality independently of the yes/no threshold, after grading."""
import numpy as np
from scipy.stats import rankdata
from features import ROOT,OUT,js,write


def main():
    y=np.asarray(js(ROOT/'key.json'),bool)
    rows=[]
    with np.load(OUT/'confirmation_scores.npz') as scores:
        m=~scores['calibration']
        groups=scores['group'][m]
        for key in scores.files:
            if key in ('group','calibration'):
                continue
            mode,name=key.split('_',1)
            for group in np.unique(groups):
                g=groups==group
                pos=y[g]
                n=int(pos.sum())
                assert n==160 and (~pos).sum()==n
                a=scores[key][m][g]
                ranks=rankdata(a,axis=0,method='average')
                auc=(ranks[pos].sum(0)-n*(n+1)/2)/(n*n)
                rows.append(dict(mode=mode,source=group,method=name,
                    auc=auc.mean(),positive_recall=(a[pos]>0).mean(),
                    negative_recall=(a[~pos]<=0).mean(),positive_rate=(a>0).mean()))
    write('ranking.csv',rows)
    for name in ('old','task_rule','matched_score','student_margin','teacher_margin'):
        subset=[r for r in rows if r['mode']=='fixed' and r['method']==name]
        print(name,'mean AUC',round(np.mean([r['auc'] for r in subset]),4),
              *[f"{r['source']} {r['auc']:.3f}/{r['positive_rate']:.3f}" for r in subset])


if __name__=='__main__':
    main()
