"""Replay the shipped runtime WITHOUT the training runner, simulator or oracle, on the captured physical trajectories."""
from pathlib import Path
import sys,os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import numpy as np,json,gzip,pickle
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
P=Path(__file__).resolve().parent
def j(p):return json.loads(p.read_bytes())
def raw(d):
 out={k:({}, {}, {}) for k in 'UT'}
 with gzip.open(d/'native.jsonl.gz','rt',encoding='utf8') as f:
  for z in map(json.loads,f):
   rr,rf,ctx=out[z[0]];v=z[2]
   if v=='ref':rf[z[3]]=z[6][7]
   elif v=='episode':rr[z[3]]=dict(bit=z[8],tr=z[9],sub=z[10])
   elif v=='edit':rr[z[3]]=dict(bit=z[11],tr=z[12],sub=z[13])
   elif v=='context':ctx[z[3]]=z
 return out
def match(a,v,C):
 tr=v['tr'];sub=v['sub'];ddi=[z[2] for z in tr];assert a.early==sub[4];C['verified_early']+=1
 for t in range(5,len(sub)):
  assert a.next(t,tr[t][0]+[tr[t][1]],sub[:t],ddi[:t],tr[4][0])==sub[t];C['verified_requests']+=1
def worker(args):
 run,model,i,seed=args;sys.path.insert(0,str(model));from session405 import Learner,act
 from value405 import u,witness,router_x
 import session405
 assert Path(session405.__file__).resolve().parent==model.resolve()
 allm={k:Learner(model,i,k) for k in 'UT'};C=Counter();rows=[];from session405 import rd;warm=rd(P/'warm1'/'initial.pkl');snap={n:rd(run/str(i)/(n+'.pkl')) for n in ('min10','min20') if (run/str(i)/(n+'.pkl')).exists()}
 for d in sorted((run/str(i)).glob('*_blind')):
  w=int(d.name.split('_')[0]);rng=np.random.default_rng(seed+91177*i+27613*w+905957);D=raw(d)
  with np.load(d/'public_before.npz') as feature:
   for k in 'UT':
    rr,rf,ctx=D[k];F=feature[k+'_x'];seq=rng.permutation(np.flatnonzero(feature[k+'_reach']));ll=allm[k];cc={}
    def mk(h):
     if h not in cc:
      z=ctx[h];cc[h]=ll.task(F[h],z[6],z[5],z[8])
     return cc[h]
    cases=j(d/(k+'_cases.json'))['records'];assert [a['h'] for a in cases]==list(seq[:len(cases)])
    for z in cases:
     h=z['h'];coins=rng.random(6);idx=rng.integers(0,999999,6);c=mk(h);q=z['groups']['feedback'];st=c.st;assert (st.b,st.p)==(z['B'],z['P']);assert (st.z is None and z['edit'] is None) or (st.z['donor']==z['edit']['donor'] and np.allclose(st.z['e'],z['edit']['e']));assert c.first==q['first'];v=rr[q['sid']];match(c.enact(c.first),v,C);route=c.after_first(rf[q['ref']],v);assert (route=='paired')==q['paired'] and c.offer==q['offer'] and abs(c.adv-q['adv'])<1e-8;C['ordinary']+=1
     def fitfresh(e):
      tup=[]
      for ia,(hh,slot,sid,rfid) in enumerate(e):
       a=mk(hh);assert a.fresh_slot(coins[2+ia],idx[ia])==slot;match(a.enact(slot),rr[sid],C);tup.append((a,slot,rf[rfid],rr[sid]))
      return c.read_fresh(tup)
     def fitpair(e):
      qq=[rr[sid] for sid in e[:3]]
      for a,v in enumerate(qq):match(c.enact(a),v,C)
      return c.read_pair(rf[e[3]],qq)
     pick=fitpair(q['extra']) if c.paid else fitfresh(q['extra']);assert pick==q['pick'];match(c.enact(pick),rr[q['revisit'][0]],C)
     shadow=None;doses=None
     def outcomes(quad):
      r0=rf[quad[0]];return np.asarray([[(0 if (r0&~v['bit']) else int(bool((v['bit']&~r0)&st.g)))-int(bool(r0&~v['bit'])),int(bool(v['bit']&st.g))] for v in [rr[uid] for uid in quad[1:]]])
     nat=outcomes(z['natural']);g0=act(warm.prevalue(st,np.zeros(5)),st);prior={'cold':g0,'final':c.first,'ordinary_B':0}
     for n,gg in snap.items():
      W,m0,*_=gg[k]['feedback'];prior[n]=act(ll.net.prevalue(st,m0.read(st),W),st)
     if 'cf' in q:
      cf=q['cf'];ch=cf['choices'];pair=fitpair(cf['paid']);obs=c.ob;fresh=fitfresh(cf['fresh']);assert (pair,fresh)==(ch['rich'],ch['fresh']);C['two_fully_replayed_routes']+=1;ys=np.mean([outcomes(v[1:])[:,0] for v in z['hold']],0);emp=np.diff(ys);pr={}
      for flag,n in [(True,'rich'),(False,'terminal')]:
       score=u(ll.net.postvalue(st,c.mem,obs,flag));pr[n]=np.diff(score).tolist()
      pr['pilot']=np.diff(u(obs[0])).tolist();pr['zero']=[0.,0.];shadow=dict(actual=emp.tolist(),pred=pr)
      stages={'cold':(warm,np.zeros(5)),'final':(ll.net,c.mem)}
      for n,gg in snap.items():
       ww,mm,net,mem,_=gg[k]['feedback'];stages[n]=(net,mem.read(st))
      doses={}
      for n,(net,mm) in stages.items():
       sv=net.postvalue(st,mm,obs,True);sel=act(sv,st);adv=net.route(router_x(st,mm,c.first,c.y0));gate=adv>0
       doses[n]=dict(paid_pick=sel,paid_value=ys[sel],would_pay=bool(gate),allocation=ys[pair if gate else fresh],predicted=adv)
     revid=act(ll.net.prevalue(st,np.zeros(5),ll.live),st);rows.append(dict(i=i,k=k,rt=z['rt'],prior=prior,initial={m:nat[ix].tolist() for m,ix in prior.items()},zero_memory_initial=revid,same_case_with_memory=c.first,nonempty_memory=any(c.km),shadow=shadow,doses=doses))
 return C,rows
def main():
 run,model,out=[P/s for s in sys.argv[1:4]];out.mkdir();cfg=j(run/'start.json');C=Counter();rows=[]
 with ProcessPoolExecutor(min(len(cfg['sources']),6)) as E:
  for c,r in E.map(worker,[(run,model,i,cfg['seed']) for i in cfg['sources']]):C.update(c);rows.extend(r)
 result={'verified':C,'intake_snapshots':{},'effect_readout':{},'masked_memory_changed_action':sum(r['zero_memory_initial']!=r['same_case_with_memory'] for r in rows),'has_retained_matching_memory':sum(r['nonempty_memory'] for r in rows)}
 for n in rows[0]['prior']:
  A=np.array([r['initial'][n] for r in rows]);result['intake_snapshots'][n]=dict(utility=A[:,0].mean(),goal=A[:,1].mean(),changed_from_warm=sum(r['prior'][n]!=r['prior']['cold'] for r in rows))
 rr=[r['shadow'] for r in rows if r['shadow']];Y=np.array([r['actual'] for r in rr])
 for name in ('rich','terminal','pilot','zero'):
  scores=np.array([r['pred'][name] for r in rr]);result['effect_readout'][name]=dict(mse_PB_EP=np.mean((scores-Y)**2,axis=0).tolist(),avg_prediction=scores.mean(0).tolist(),actual=Y.mean(0).tolist(),n=len(Y))
 dr=[r['doses'] for r in rows if r['doses']];result['conditional_practice_snapshots']={}
 for n in dr[0]:
  v=[d[n] for d in dr];result['conditional_practice_snapshots'][n]=dict(n=len(v),same_failure_and_matched_pilot=np.mean([a['paid_value'] for a in v]),route_only_with_final_readers=np.mean([a['allocation'] for a in v]),would_pay=sum(a['would_pay'] for a in v),paid_decisions_changed_from_warm=sum(d[n]['paid_pick']!=d['cold']['paid_pick'] for d in dr))
 (out/'result.json').write_text(json.dumps(result,default=lambda a:a.tolist(),allow_nan=False),encoding='utf8')
 with gzip.open(out/'cases.jsonl.gz','xt',encoding='utf8') as f:
  for q in rows:f.write(json.dumps(q,separators=(',',':'))+'\n')
 print(result['verified'])
if __name__=='__main__':main()

