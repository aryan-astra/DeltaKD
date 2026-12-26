import numpy as np
z=np.load('results/v2/predictions.npz')
d=z['domain']
import json
y=np.array(json.load(open('results/gold.json')))[:,None]
def balanced(group):
    a=z[group].copy()
    for name in np.unique(d):
        mask=d==name
        ids=np.arange(mask.sum())%5
        for i in range(5):
            a[np.where(mask)[0][ids==i]]-=z[group][np.where(mask)[0][ids!=i]].mean(0)
        a[mask]/=a[mask].std(0).clip(.001)
    return a
for group in ['proposed','old','score','student','old_student','self','old_score','student_margin','teacher_margin','matched_residual','matched_orthogonal','matched_self','matched_score_label']:
 a=balanced(group)
 print(group,np.round([100*((a[d==t]>0)==y[d==t]).mean() for t in ['yelp','amazon','dynasent','qqp','paws','redis']],2))
for w in (0,.25,.5,.75,1):
 a=w*balanced('proposed')+(1-w)*balanced('score')
 print('blend',w,np.round([100*((a[d==t]>0)==y[d==t]).mean() for t in ['yelp','amazon','dynasent','qqp','paws','redis']],2))
