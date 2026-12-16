"""Compute-matched controls on two further independently executed panels. No candidate selection here."""
from factrun393 import *
from factmatched393 import Ensemble as Matched
def hprior(k,source,fit):
 w=policy_load(source/'prior_before_inquiry.pt')[k];return load_weights(w,fit)
def load_weights(w,fit):
 ob=Matched(fit,113);ob.mu=w['mu'];ob.sd=w['sd'];ob.p=w['p']
 for net,m in zip(ob.ms,w['nets']):net.load_state_dict(m)
 return ob
def runjob(ar):
 i,source,r,c,w=ar;B.setup_cpu();torch.set_num_threads(1);o=Work.__new__(Work);o.i=i;o.c=c;o.w=w;o.st=Study391(i,c,r);o.d=o.st.d;o.md=glob(i);o.f={k:load_f(i,k) for k in K};o.models={};o.opt={k:'old' for k in K};o.co=Counter();ds=source/str(i);fitlog={}
 for n,k in enumerate(K):
  fit,cal,ear=fit_data(i,k);prior=hprior(k,ds,fit);oldcal=Experience(cal,prior);mats={x:[] for x in ('active','uniform')}
  for j in range(2 if w else 8):
   p=ds/f'{j:03}_practice';q=js(p/'bought.json');before=arr(p/'before_test.npz')
   for arm in mats:
    hh=np.array([t['h'] for t in q[k+'/'+arm]['rows']],int);mats[arm].append(before[k+'_x'][hh])
  data=arr(ds/(k+'_personal_comparisons.npz'));plans={'before':Plan(prior,oldcal)}
  for arm,li in mats.items():
   tt=arm+'_';rows={name[len(tt):]:v for name,v in data.items() if name.startswith(tt)};rows['x']=np.concatenate(li);af=sub(rows,rows['fold']<3);ac=sub(rows,rows['fold']>=3);assert len(rows['x'])==len(rows['ids']);cc=copy.deepcopy(oldcal);cc.observe(ac,net=prior);plans['remember_'+arm]=Plan(prior,cc)
   rate=copy.deepcopy(prior);seed0=c['seed']+i*967+n*129+99;res=rate.train(fit,seed0,10 if w else 96,reference=af);fitlog[k+'/'+arm]=res;cp=Experience(cal,rate);cp.observe(ac,net=rate);plans['archive_more' if arm=='active' else 'uniform_archive_matched']=Plan(rate,cp);policy_save(o.d/(k+'_matched_archive_'+arm+'.pt'),rate.state())
   for nm in (['replay_active','archive_more'] if arm=='active' else ['replay_uniform']):
    trained=load_weights(policy_load(ds/(k+'_'+nm+'.pt')),fit);ca=Experience(cal,trained);ca.observe(ac,net=trained);plans['archive_highrate' if nm=='archive_more' else nm]=Plan(trained,ca)
  for pp in plans.values():pp.early_fit(ear)
  o.models[k]=plans
 put(o.d/'fit.json',fitlog);result=defaultdict(Counter)
 for j in range(1 if w else 2):
  q=o.evaluate('blind',j)
  for k,z in q.items():
   for nm,v in z.items():result[k+'/'+nm].update(v)
 put(o.d/'summary.json',dict(scores=result,cost=o.co));return result,o.co
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');w=ap.parse_args().wire;source=H/('fact_wire1' if w else 'fact1');assert js(source/'exit.json')['complete'];r=H/('rate_wire1' if w else 'rate1');r.mkdir();c=js(source/'start.json')['cfg'];c['starts']['blind']=2131000000 if w else 2141000000;c['lottery']+=39301
 put(r/'start.json',dict(cfg=c,source=str(source),pinned={n:filehash(H/n) for n in ('fact393.py','factmatched393.py','ratetest393.py','RATE_NOTE.md')}));ok=False;start=time.monotonic();co=Counter();scores=defaultdict(Counter)
 try:
  with ProcessPoolExecutor(max_workers=min(4,len(c['sources']))) as ex:
   for q,cc in ex.map(runjob,[(i,source,r,c,w) for i in c['sources']]):
    co.update(cc)
    for nm,v in q.items():scores[nm].update(v)
  put(r/'summary.json',dict(scores=scores,cost=co));ok=True
 finally:put(r/'exit.json',dict(complete=ok,seconds=time.monotonic()-start))
if __name__=='__main__':main()
