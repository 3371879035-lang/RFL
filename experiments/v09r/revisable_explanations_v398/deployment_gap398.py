"""Locate discrepancy between evidence forecasting and selecting the highest forecast in the full task. Descriptive, not a new intervention."""
from read398 import P,J,K,U,store
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
def one(i):
 r=P/'run1'/str(i);s=defaultdict(Counter)
 for d in sorted(r.glob('*_blind')):
  gr=J(d/'whole_grade.json');cmd=J(d/'preassigned.json');subs=J(d/'whole_issued_executions.json')
  for k in K:
   q=dict(np.load(d/(k+'_public_model.npz')));com=cmd[k]['commands'];M=s[k]
   for h,rec in enumerate(gr[k]['rows']):
    g=int(q['g'][h]);b=int(q['b'][h]);B=rec['B']['bit'];obs=rec['score'];raw0=subs[k][h]['natural']['bit'];m0=bool(raw0&g);field='met' if m0 else 'miss';e0=obs['last']-obs['initial'];M.update(n=1,orig_met=int(m0),weather_practice_eligible=int(q['reach'][h] and sum(q['legal'][h])>1),changed_code_initial_last=int(com['initial'][h]!=com['last'][h]),last_better=int(e0>0),last_worse=int(e0<0),last_minus_initial=e0);M['last_minus_initial/'+field]+=e0
    if not q['reach'][h]:continue
    vs=[v for v in range(4) if v!=b and q['legal'][h,v]];y={int(a):U(B,v['bit'],g)-obs['natural'] for a,v in rec['legit'].items()}
    if not vs:continue
    pred={2*b:0.,2*b+1:sum(q['base'][h,v,1] for v in vs)/len(vs)}
    for v in vs:pred[2*v]=float(q['base'][h,v,0]);pred[2*v+1]=float(q['base'][h,v,2])
    v0=com['ordinary'][h];assert v0 in pred and np.isclose(pred[v0],max(pred.values()),atol=1e-6) and y[v0]==obs['ordinary']-obs['natural']
    for a in pred:
     if a!=2*b:M['available']+=1;M['all_forecast']+=float(pred[a]);M['all_real']+=y[a]
    if v0!=2*b:
     M['ordinary_changed']+=1;M['selected_forecast']+=float(pred[v0]);M['selected_real']+=y[v0];M['selected_harm']+=int(y[v0]<0);M['selected_help']+=int(y[v0]>0)
     if y[v0]!=0:M['selected_nonzero']+=1
    M['all_eligible']+=1
 return i,dict(s)
def main():
 r=P/'run1';assert J(r/'exit.json')['complete'];out={};total=defaultdict(Counter)
 with ProcessPoolExecutor(max_workers=4) as pool:
  for i,ss in pool.map(one,range(8)):
   out[i]=ss
   for k,q in ss.items():total[k].update(q)
 store(P/'deployment_gap.json',dict(scope='Actual A held panels using unchanged ordinary head forecasts and same measured whole programs. Descriptive conditional means after selection, not a single proven cause of drift.',metrics=total,sources=out));print({k:(o['ordinary_changed'],o['selected_forecast'],o['selected_real']) for k,o in total.items()})
if __name__=='__main__':main()

