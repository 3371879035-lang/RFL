"""Counterfactual policy replay on complete pre-executed intervention menu; never claimed as a new native run.
tape1 first measurement, held[0] second, held[1] confirmation, held[2:] evaluation.
No natural scores or conditions from the latter two tapes determine choices."""
from pathlib import Path
import sys,json,pickle,csv
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from adaptive404 import receipt,joint
from inquire404 import CrossExam
P=Path(__file__).resolve().parent
def j(p):return json.loads(p.read_bytes())
def worker(a):
 run,i,names=a;models={}
 for n in names:
  with (run/str(i)/(n+'.pkl')).open('rb') as f:models[n]=pickle.load(f)
 rows=[]
 for d in sorted((run/str(i)).glob('*_blind')):
  for k in 'UT':
   for r in j(d/(k+'_cases.json'))['samples']:
    if 'q' not in r:continue
    n0=len(r['ts']);row={'i':i,'k':k,'root':r['root'],'multi':n0>1,'v':{}};s=r['sg'];xs=[{'xf':np.asarray(x)} for x in r['X']]
    for n in names:
     m=models[n][k];z=CrossExam(m,xs,s);q,_=z.first(r['first_test']);xx=r['held'][q][0];idx,p,mu,est=z.second(xx);cf=r['held'][idx][1];keep,_=z.whole({'Y':[cf['Y'][0],cf['Y'][p]]});future=r['held'][idx][2:];sp=np.array([joint(receipt(x,s)) for x in future]);ut=float(np.mean([v['Y'][keep]-v['Y'][0] for v in future]));row['v'][n]=[q,idx,keep,float(sp.mean()),ut,float(((sp-est[idx,0])**2).mean()),m.tag]
    rows.append(row)
 return rows
def main():
 run,out=P/sys.argv[1],P/sys.argv[2];out.mkdir();assert j(run/'exit.json')['complete'];S=j(run/'start.json')['cfg']['sources'];names=[n for n in ('initial','min10','min20','last') if (run/str(S[0])/(n+'.pkl')).is_file()]
 with ProcessPoolExecutor(min(4,len(S))) as ex:R=sum(ex.map(worker,[(run,i,names) for i in S]),[])
 def summ(R):
  A={}
  for n in names:
   vv=[r['v'][n] for r in R];st=np.array([v[:6] for v in vv]);ds=st-np.array([r['v']['initial'][:6] for r in R]);A[n]=dict(n=len(R),support=float(st[:,3].mean()),gain=float(st[:,4].mean()),brier=float(st[:,5].mean()),testing_changed_from_initial=int((ds[:,0]!=0).sum()),local_vs_initial=[int((ds[:,3]>0).sum()),int((ds[:,3]<0).sum())],outcome_vs_initial=[int((ds[:,4]>0).sum()),int((ds[:,4]<0).sum())],active_fits=sorted(set(v[-1] for v in vv)))
  return A
 D={'all':summ(R),'multi':summ([r for r in R if r['multi']])};(out/'result.json').write_text(json.dumps(D,indent=2),encoding='utf8');print({n:[v['n'],v['support'],v['gain']] for n,v in D['multi'].items()})
if __name__=='__main__':main()
