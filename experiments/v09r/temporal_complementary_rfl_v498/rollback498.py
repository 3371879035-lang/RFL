"""Descriptive check after STOP_T; A/O labels from third-party scorer, no resimulation."""
from audit498 import read,raw,ci,save
import numpy as np
rows=[]
for h,proof in zip(raw('T.cover'),raw('T.cgrade'),strict=True):
 if not proof:continue
 wins=[sum(f['decisions']['pick'][i]['bit']==3 for f in proof) for i in (0,1,3)]
 rates=1/(1+np.exp(-h['terminal']['raw'][:2,2]))
 rows.append((h['r'],wins,rates,h['terminal']['pick']))
retained={g['root'] for g in read('gateT.json')['report']['coverage']['details'] if g['cover']}
out={}
for cohort,a in [('local',rows),('rollback',[v for v in rows if v[-1]==1]),('retained',[v for v in rows if v[0] in retained])]:
 y=np.array([m[1] for m in a]);q=np.array([m[2].tolist() for m in a])
 out[cohort]=dict(n=len(a),O_A_final=y.sum(0),pred_A_O=q.mean(0),obs_A_O=y[:,[1,0]].mean(0)/32,AminusO=ci((y[:,1]-y[:,0])/32))
save('rollback.json',out)
