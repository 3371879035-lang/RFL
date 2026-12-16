"""Physical records and action chronology only. Do not run the learner or plant."""
from pathlib import Path
import json,gzip,argparse
from collections import Counter,defaultdict
import numpy as np
from evidence400 import category,u
from policy400 import prep,state,design,LIVE
P=Path(__file__).resolve().parent
def j(p):return json.loads(p.read_bytes())
def put(p,z):
 with p.open('x',encoding='utf8') as f:json.dump(z,f,separators=(',',':'),ensure_ascii=False,allow_nan=False,default=lambda v:v.tolist())
def main(r):
 assert j(r/'exit.json')['complete'];C=j(r/'start.json')['cfg'];rules=j(P/'library1/rules.json');M=defaultdict(Counter);E={};per={};cost=Counter();out=r/'readout';out.mkdir(exist_ok=True);seen={k:set() for k in 'UT'}
 for i in C['sources']:
  s=r/str(i);rows=j(s/'records.json');local=defaultdict(Counter)
  for pan in range(C['n_panels']):
   d=s/f'{pan:03}_blind';cc=j(d/'cost.json');cost.update(cc);ct=Counter();public=dict(np.load(d/'public_before.npz'))
   with gzip.open(d/'experiments.jsonl.gz','rt',encoding='utf8') as f:log=[json.loads(line) for line in f]
   for k in 'UT':
    facts=j(d/(k+'_inputs.json'));R={};idsr={};tapes={};issues={};q2={};nom={};decs={};menus={};seals={};used=set();roots=facts['roots'];keys={(i,rt) for rt in roots};assert not keys&seen[k];seen[k].update(keys)
    def pub(h,n):return public[k+'_'+n][h]
    def inc(n,**vals):M[k+'/'+n].update(vals);local[k+'/'+n].update(vals)
    for ix,line in enumerate(log):
     kk,st,tg,*v=line
     if kk!=k:continue
     if tg=='tape_registered':
      h,rt,t,sha=v;assert rt==roots[h] and (h,t) not in tapes;tapes[h,t]=sha
     elif tg=='issue':
      h,rt,t,p,tm,obs,a=v;issues[h,t,p]=(ix,tm,obs,a)
     elif tg=='finished':
      sid,h,rt,t,p,e,dc,y,tr,req=v;assert rt==roots[h] and (h,t) in tapes and (h,t,p) not in idsr and sid not in R and 0<=y<=3 and len(tr)==len(req);assert (st=='future' and t>=3 and h in seals) or (st=='investigation' and t<3);assert req[:3]==pub(h,'Q').tolist() and [o[2] for o in tr[:3]]==pub(h,'A').tolist() and [o[0]+[o[1]] for o in tr[:4]]==pub(h,'O').tolist()
      if p==-2:assert req[3]==(pub(h,'ab')[0] if pub(h,'ab')[0]>=0 else tr[3][1]) and all(req[tm]==tr[tm][1] for tm in range(4,len(tr)))
      else:
       assert req[3]==pub(h,'q3') and tr[3][2]==pub(h,'e3') and tr[4][0]+[tr[4][1]]==pub(h,'o4').tolist() and req[4]==e==(facts['b'][h] if p==-1 else rules[p]['e']) and facts['legal'][h][e];act=None
       if p>=0 and rules[p]['a']>=0:
        x=prep(pub(h,'x'),facts['b'][h],facts['g'][h],facts['legal'][h]);rule=rules[p]
        for tm in range(5,len(tr)):
         o=tr[tm][0]+[tr[tm][1]];z=design(x,e,tm,state(o,tr[tm-1][2],tr[4][2],req[tm-1],tr[4][0]),np.zeros(LIVE,'f'),1)
         if all((z[c]<=v if left else z[c]>v) for c,v,left in rule['when']):act=[tm,rule['a']];break
       assert act==dc and all(req[tm]==(dc[1] if dc and dc[0]==tm else tr[tm][1]) for tm in range(5,len(tr)))
      if dc:
       ii,tm,o,a=issues.pop((h,t,p));assert ii<ix and [tm,a]==dc and o==tr[tm][0]+[tr[tm][1]]
      R[sid]=(ix,y,tr,req);idsr[h,t,p]=sid;ct.update(paths=1,steps=len(tr),reference=int(p==-2))
     elif tg=='menu':
      h,ids,old,one,rnd=v;menus[h]=(ix,ids,old,one,rnd)
     elif tg=='q2':
      h,n,p,rank=v;q2[h,n]=(ix,p,rank)
     elif tg=='confirm':
      h,n,p,mu=v;nom[h,n]=(ix,p,mu)
     elif tg=='decision':
      h,n,p,keep,est=v;decs[h,n]=(ix,p,keep,est)
     elif tg=='lock':
      h,choices=v;seals[h]=(ix,choices)
     else:raise ValueError(tg)
    def receipt(h,t,p,rr,maxi):
     sids=[idsr[h,t,x] for x in (-2,-1,p)];assert sids==[rr[n] for n in ('ref','base','action')];vals=[R[v] for v in sids];assert all(v[0]<maxi for v in vals);used.update(sids);ref,base,run=vals;g=facts['g'][h];dy=u(ref[1],run[1],g)-u(ref[1],base[1],g);assert dy==rr['delta'] and sum(len(v[2]) for v in vals)==rr['steps'];cl=category(run[2:],base[2:]);assert cl>=2 or run[1]==base[1];return dy,cl
    for row in [v for v in rows if v['k']==k and v['pan']==pan]:
     h=row['h'];first=row['q1'];ix,ids,old,one,rnd=menus[h];assert one==first==old[0] and ids==row['ids'] and old==row['old'] and len(set(ids))==len(ids) and all(rules[z]['e']==rules[first]['e'] for z in old) and len({rules[z]['e'] for z in ids})>=2;L,lock=seals[h];assert lock==row['locked'];Y=np.asarray(row['held']);n,p=Y.shape;assert n==C['held_tapes'] and p==len(ids);assert len({tapes[h,t] for t in range(3,3+n)})==n
     for t,receipts in enumerate(row['receipts']):
      for a,rc in enumerate(receipts):assert Y[t,a]==receipt(h,3+t,ids[a],rc,float('inf'))[0]
     mean=Y.mean(0);oldmax=max(0.,max(mean[ids.index(p)] for p in old));allmax=max(0.,float(mean.max()));inc('opportunity',families=1,tapes=n,menu=len(ids),old=len(old),old_positive=int(oldmax>0),expanded_positive=int(allmax>0),newly_reachable=int(allmax>0 and oldmax<=0),larger_positive=int(allmax>oldmax),upper_old=oldmax,upper_expanded=allmax);vals={}
     for name,a in row['arms'].items():
      qi,p2,rank=q2[h,name];ci,pr,mu=nom[h,name];ki,pn,keep,post=decs[h,name];assert ix<qi<ci<ki<L and receipt(h,0,first,row['r1'],qi)[0]==row['r1']['delta'];assert p2==a['q2'] and p2!=first and (p2 in old if name=='narrow' else p2 in ids);assert p2==(rnd if name=='random' else max(rank,key=lambda vv:round(vv[1],12))[0]);yy,cl=receipt(h,1,p2,a['r2'],ci);yy2,cl2=receipt(h,2,pr,a['confirmation'],ki);assert mu==a['pred'] and pr==pn==a['nom']==[first,p2][int(np.argmax(mu))];assert keep==lock[name]==(pr if post>1e-10 else -1) and post==a['after'];v=Y[:,ids.index(keep)] if keep>=0 else np.zeros(n,int);vals[name]=v;op=max(0.,*[mean[ids.index(t)] for t in (first,p2)]);inc('arm/'+name,families=1,tapes=n,utility=int(v.sum()),help=int((v>0).sum()),harm=int((v<0).sum()),help_families=int(v.sum()>0),harm_families=int(v.sum()<0),new_early=int(rules[p2]['e']!=rules[first]['e']),physically_switched=int(cl>=2),changed_with_answer=int(p2!=row['arms']['deaf']['q2']),two_tried_positive=int(op>0),positive_utility_available=op,kept=int(keep>=0),logical_episodes=9,logical_steps=row['r1']['steps']+a['r2']['steps']+a['confirmation']['steps'])
     for a,b in [('wide','narrow'),('wide','deaf'),('wide','random')]:
      y=vals[a]-vals[b];inc('paired/'+a+':'+b,families=1,different_second=int(row['arms'][a]['q2']!=row['arms'][b]['q2']),different_kept=int(lock[a]!=lock[b]),utility=int(y.sum()),help=int((y>0).sum()),harm=int((y<0).sum()),help_families=int(y.sum()>0),harm_families=int(y.sum()<0))
      ky=k+'/'+a+':'+b+('/positive' if y.sum()>0 else '/negative')
      if y.sum()!=0 and ky not in E:E[ky]=dict(source=i,k=k,panel=pan,root=row['root'],first=first,first_effect=row['r1']['delta'],q2=[row['arms'][nm]['q2'] for nm in [a,b]],held=[vals[a],vals[b]])
    assert used==set(R) and not issues
   assert all(cc[n]==ct[n] for n in ['paths','reference','steps'])
  per[i]=dict(local)
 put(out/'all.json',dict(metrics=dict(M),by_source=per,examples=E,cost=cost));print(dict(cost))
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);main(P/ap.parse_args().run)

