"""Change the next experiment, not the score. Value unmeasured first/second-action relationships as unknown."""
from rehearse400 import V,Board,Library,prep,j,P,put,TAUS
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import numpy as np,gzip,time,argparse
class Investigator:
 def __init__(self,lib,x,legal,T,tau):
  self.T=T;self.tau=tau;self.mem={};main=lib.menu(x,legal,None);self.old=main['ids'];self.first=self.old[0]
  for e in legal:
   e=int(e);m=lib.menu(x,[e],None);db=lib.db[e];root=list(zip(db['src'].tolist(),db['k'].tolist(),db['root'].tolist()));assert len(root)==len(set(root))
   for col,pid in enumerate(m['ids']):
    y=m['H'][:,col];self.mem[pid]=m['w'],y,root,dict(zip(root,y))
 def posterior(self,pid,seen):
  w,Y,root,_=self.mem[pid];w=w.copy()
  for q,o in seen:
   u,y,_,index=self.mem[q];uncond=u@self.T[y+2,o+2];like=np.array([self.T[index[rt]+2,o+2]/uncond if rt in index else 1. for rt in root]);w*=like
  return w/w.sum()
 def estimate(self,pid,seen):
  w=self.posterior(pid,seen);y=self.mem[pid][1];samples=[val for q,val in seen if q==pid];return float((self.tau*(w@y)+sum(samples))/(self.tau+len(samples)))
 def value(self,q,seen):
  w=self.posterior(q,seen);Y=self.mem[q][1];probs=w@self.T[Y+2];out=0.
  for y,p in zip(range(-2,3),probs):
   z=[*seen,(q,y)];out+=p*max(0.,self.estimate(self.first,z),self.estimate(q,z))
  return float(out)
 def choose(self,nm,y,ran):
  cand=[p for p in (self.old if nm=='narrow' else self.mem.keys()) if p!=self.first];obs=[] if nm=='deaf' else [(self.first,y)];v={p:self.value(p,obs) for p in cand};return (ran if nm=='random' else max(cand,key=lambda p:round(v[p],12))),v
def source(args):
 i,r,C,wire=args;W=V.World(i,C,r);lib=Library();laws=j(V.LAST/'app1'/str(i)/'library.json');ips={k:V.init394(i,k)['augmented'] for k in ['U','T']};prior=j(P/'family1'/str(i)/'end.json')['kernels'];rows=[]
 for pan in range(C['n_panels']):
  Z,_,d,up,co=W.panel('blind',pan,C['pool']);cost=Counter({'up/'+s:int(z) for s,z in up.items()});cost.update(co)
  with gzip.open(d/'experiments.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
   for k,init in ips.items():
    z=Z[k];b,_=V.public_rule(z,laws[k],init);wide=np.asarray(z['legal']).sum(1)>=2;order=np.random.default_rng(C['seed']+i*321+113*(k=='T')+23*pan);receivers=order.permutation(np.flatnonzero(z['reach']&wide))[:C['tickets']];board=Board(W,k,z,b,None,f,C,'blind',pan,i,lib);cnt=np.array(prior[k]['counts']);T=cnt/cnt.sum(1)[:,None];tau=float(TAUS[np.argmin(prior[k]['errors'])]);put(d/(k+'_inputs.json'),dict(roots=z['ids'],b=b,g=z['g'],legal=z['legal'],receivers=receivers,T=T,tau=tau))
    for hh in receivers:
     h=int(hh);x=prep(z['x'][h],b[h],z['g'][h],z['legal'][h]);J=Investigator(lib,x,np.flatnonzero(z['legal'][h]),T,tau);ids=list(J.mem);q1=J.first;ran=int(order.choice([p for p in ids if p!=q1]));board.stage='investigation';board.note('menu',h,ids,J.old,q1,ran);r1=board.ask(h,0,q1);pinned={};cases={}
     for nm in ['narrow','wide','deaf','random']:
      q2,value=J.choose(nm,r1['delta'],ran);board.note('q2',h,nm,q2,[(p,val) for p,val in value.items()]);r2=board.ask(h,1,q2);obs=[(q1,r1['delta']),(q2,r2['delta'])];mu=[J.estimate(p,obs) for p in (q1,q2)];nom=(q1,q2)[int(np.argmax(mu))];board.note('confirm',h,nm,nom,mu);rc=board.ask(h,2,nom);after=J.estimate(nom,[*obs,(nom,rc['delta'])]);keep=nom if after>1e-10 else -1;pinned[nm]=keep;cases[nm]=dict(q2=q2,nom=nom,keep=keep,r2=r2,confirmation=rc,pred=mu,after=after,early1=lib.rule[q1]['e'],early2=lib.rule[q2]['e']);board.note('decision',h,nm,nom,keep,after)
     board.stage='sealed';board.note('lock',h,pinned);board.stage='future';ground=[];receipts=[]
     for t in range(3,3+C['held_tapes']):
      rc=[board.ask(h,t,pid) for pid in ids];ground.append([o['delta'] for o in rc]);receipts.append(rc)
     rows.append(dict(k=k,pan=pan,i=i,h=h,root=int(z['ids'][h]),ids=ids,old=J.old,rand=ran,q1=q1,r1=r1,arms=cases,locked=pinned,held=ground,receipts=receipts))
    cost.update(board.count)
  put(d/'cost.json',cost)
 put(W.d/'records.json',rows);return i
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');w=ap.parse_args().wire;C=j(P/'family1/start.json')['cfg'];C.update(j(P/'proposal_contract.json'));r=P/('proposal_wire1' if w else 'proposal1');r.mkdir()
 if w:C.update(sources=[7],workers=1,starts=C['wire_starts'],pool=32,tickets=1,n_panels=1,held_tapes=2)
 put(r/'start.json',dict(cfg=C));t=time.monotonic();ok=False
 try:
  with ProcessPoolExecutor(max_workers=C['workers']) as ps:
   for i in ps.map(source,[(i,r,C,w) for i in C['sources']]):print(i,flush=True)
  ok=True
 finally:put(r/'exit.json',dict(complete=ok,seconds=time.monotonic()-t))
if __name__=='__main__':main()

