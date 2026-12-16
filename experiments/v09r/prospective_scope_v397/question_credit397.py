"""Train what to ask from earlier real tests. Replay of the physically purchased two-option A menu, never learn the unchosen outcome."""
from pathlib import Path
import json,gzip,math
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
P=Path(__file__).resolve().parent
def J(d):return json.loads(d.read_text(encoding='utf8'))
def feat(ticket,h,src):
 ix=ticket['eligible'].index(h);s=np.r_[0.,src];p=np.r_[0.,ticket['prior'][ix]];v=np.r_[0.,ticket['updated'][ix]];a=int(s.argmax());f=ticket['features'][ix]
 return np.r_[p[1:],v[1:],s[1:],p.max()-p[a],v.max()-v[a],abs(s-v).mean(),abs(p-v).mean(),f[-5],1/(1+max(0.,-ticket['near'][ix])),float(s.max()>0),float(a!=p.argmax()),float(a!=v.argmax())]
def target(rec,actual,src,op):
 d=np.r_[0.,actual['real_delta']];s=np.r_[0.,src];h=actual['actual']['h'];ix=rec['eligible'].index(h);p=int(np.r_[0.,rec['prior'][ix]].argmax());q=int(np.r_[0.,rec['updated'][ix]].argmax());best=int(s.argmax());invalid=int(d.max()>d[best]);return dict(falsifies=invalid,source_positive=int(s.max()>0),invalid_positive=int(invalid and s.max()>0),useful_target=int(d.max()>0),source_all_ties=int(np.ptp(s)==0),invalid_untied_source=int(invalid and np.sum(s==s.max())==1),all_zero_here=int(np.ptp(d)==0),cost_steps=int(actual['actual']['steps']+op['steps']),actual_after_minus_before=int(d[q]-d[p]))
def train(xx,yy):
 X=np.array(xx);y=np.array(yy);mu=X.mean(0);sd=np.sqrt(X.var(0)+.04);v=(X-mu)/sd;co=np.linalg.solve(v.T@v+12*np.eye(X.shape[1]),v.T@(y-y.mean()));return mu,sd,co,y.mean()
def run(arg):
 r,dst,i,argn=arg;base=r/str(i);sums=defaultdict(Counter);hist={k:([],[]) for k in 'UT'};rns={k:np.random.default_rng(3971623+171*i+int(k=='T')) for k in 'UT'};events={}
 with gzip.open(dst/f'{i}_trace.jsonl.gz','xt',encoding='utf8',compresslevel=2) as log:
  def out(a):log.write(json.dumps(a,separators=(',',':'))+'\n')
  for j in range(argn):
   d=base/f'{j:03}_practice';ask=d/'witness_chosen_before_its_outcome.json'
   if not ask.exists():continue
   # Read ONLY the forecasts already frozen before this witness, and source facts already paid for.
   intents=J(ask);sources=J(d/'source_actual_facts.json');acts={}
   for k in 'UT':
    xx,yy=hist[k];model=train(xx,yy) if yy else None;rows=[];R=rns[k];randoms=[]
    for t,(a,y,cs) in enumerate(zip(intents[k]['inquire'],intents[k]['yoked'],sources[k]['inquire'])):
     if a['why']!='failure' or len(a['eligible'])<2:continue
     p=[a['chosen'],y['chosen']];assert p[1]==a['random_before_receipt'];g=cs['g'];c=cs['c'];B=cs['B']
     def u(z):return -1 if B&~z else int(bool(z&~B&g))
     src=[u(cs[s])-u(c) for s in ['N','L','R']];X=np.array([feat(a,h,src) for h in p]);coin=int(R.integers(2));explore=bool(R.random()<.25);score=[0,0] if model is None else ((X-model[0])/model[1]@model[2]+model[3]).tolist();m=coin if explore or score[0]==score[1] else int(np.argmax(score));ids=dict(learned=m,disagreement=0,prescheduled=1,coin=coin);rows.append((t,a,cs,src,X,ids,score,explore))
     out(['ask',j,k,t,len(yy),cs['root'],p,ids,score,explore])
    acts[k]=rows
   # Only now open witness results to grade. The learner stores exactly one chosen ticket per trial.
   facts=J(d/'witness_actual_and_update.json')['receipts']
   for k,rows in acts.items():
    for t,a,cs,src,X,ids,score,explore in rows:
     two=[facts[k][name][t] for name in ('inquire','yoked')];assert two[0]['source_delta']==src==two[1]['source_delta'];v=[target(a,g,src,cs) for g in two];m=ids['learned'];assert two[m]['actual']['h']==[a['chosen'],a['random_before_receipt']][m]
     for name,ii in ids.items():
      s=sums[k+'/'+name];s.update(v[ii]);s.update(n=1,unique_menu=int(a['chosen']!=a['random_before_receipt']),different_from_disagreement=int(two[0]['actual']['root']!=two[ii]['actual']['root']),different_from_prescheduled=int(two[1]['actual']['root']!=two[ii]['actual']['root']),paid_conditional=int(not explore))
     hist[k][0].append(X[m]);hist[k][1].append(v[m]['falsifies']);out(['result',j,k,t,[row['actual']['root'] for row in two],[x['falsifies'] for x in v],m,v[m]['falsifies']])
     key=k+('/find' if v[m]['falsifies']>v[0]['falsifies'] else '/miss')
     if not explore and v[m]['falsifies']!=v[0]['falsifies'] and key not in events:events[key]=dict(source=i,wave=j,source_root=cs['root'],source_effect=src,score=score,selected=m,witnesses=[row['actual']['root'] for row in two],target_effects=[row['real_delta'] for row in two])
  for k,(x,y) in hist.items():
   mu,sd,w,minc=train(x,y);np.savez_compressed(dst/f'{i}_{k}_next.npz',mu=mu,sd=sd,w=w,mean=minc,fit_n=len(y))
 z=dict(metrics=sums,events=events)
 (dst/f'{i}.json').write_text(json.dumps(z,indent=2),encoding='utf8');return z
def main():
 r=P/'run1';e=J(r/'exit.json');assert e['complete'] and (r/'paired_question/all.json').exists();C=J(r/'start.json')['cfg'];dst=r/'question_credit';dst.mkdir();M=defaultdict(Counter);ex={}
 with ProcessPoolExecutor(max_workers=4) as pool:
  for z in pool.map(run,[(r,dst,i,e['waves']) for i in C['sources']]):
   for k,v in z['metrics'].items():M[k].update(v)
   for k,v in z['events'].items():ex.setdefault(k,v)
 (dst/'all.json').write_text(json.dumps(dict(metrics=M,examples=ex),indent=2),encoding='utf8')
if __name__=='__main__':main()
