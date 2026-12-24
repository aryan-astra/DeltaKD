import numpy as np,json
from data import ROOT, save
from verify import js
from learn import features
with np.load(ROOT/'test_matched_scores.npz') as m:
    a=m['p'][::19,0,:,2]
b=np.array([r['scores'] for r in js('demo_student_answers.json')])
i=np.flatnonzero(a.argmax(1)!=b.argmax(1))
print('changed',i,a[i],b[i])
x,_=features('demo_student')
with np.load(ROOT/'student.npz') as m:
    z=x[:,0]@m['w']-m['b']
np.testing.assert_allclose(z,b,atol=1e-5)
info=dict(n=len(a),changed_indices=i.tolist(),reference=a[i].tolist(),live=b[i].tolist(),
          max_delta=float(np.abs(a-b).max()),same_batch_max_delta=float(np.abs(z-b).max()))
print(info)
save(ROOT/'demo_drift.json',info)
