from env465 import *
from brain463 import Brain
from agent465 import Agent,FEE,norm
from types import SimpleNamespace as NS
from functools import lru_cache
from scipy.optimize import linear_sum_assignment
import copy,itertools
@lru_cache(None)
def base():
 m=rd('model.json');return Brain({k:v for k,v in m.items() if k!='ids'})
def broker(r,override=None):
 B=base();K=len(B.rules);a=policy_map(r,K) if override is None else override
 q=list(range(len(B.q)));random.Random(w.seed('465/qhandles',r)).shuffle(q)
 M=NS(**{k:getattr(B,k) for k in ('I','z','nb','x','globalT')},U=B.U[:,a],P=B.P[:,q,:],O=B.O[:,a,:],
      q=np.array([(a.index(i),a.index(j),l) for i,j,l in B.q[q]]))
 return M,a,q
def job(r,e,law,t,q,full):
 B=base();i,j,l=B.q[q];s=spec(r,e,2000+t,law,int(l))
 return symbol(w.rr(s,r,B.rules[i],full),w.rr(s,r,B.rules[j],full))
def grades(r,e,law,start,n,full):
 B=base();return [[w.rr(s,r,k,full)['bit'] for k in B.rules] for t in range(start,start+n) for s in [spec(r,e,t,law)]]
def utility(bits):
 b=np.asarray(bits);return (((b&1)>0).astype(float)+((b&2)>0)).mean(0)/2
def slopes():return rd('voi_model.json')['slopes']
def calroot(item):
 split,r,sl=item;M,a,qmap=broker(r);mem=None;data=[]
 for e,law in enumerate(schedule(r,'s',4)):
  o=obsrole(r,e,law,e==0,base().rules);x=context(o);s=Agent(M,x,mem,sl);live=s.finish()['mem'];path=True
  us=utility(grades(r,e,law,4400,24,False))
  for t in (0,1):
   p=s.plan(t);q=p['q'];v=job(r,e,law,t,qmap[q],False);before=s.dec();s.accept(q,v['symbol']);after=s.dec()
   data.append(dict(root=r,e=e,t=t,g=p['gross'],y=us[a[after]]-us[a[before]],reachable=path,issued=p['buy'],q=qmap[q]))
   path=path and p['buy']
   if path:live=s.finish()['mem']
  mem=live
 return data
def slfit(rows):
 result=[]
 for t in (0,1):
  y=[z for z in rows if z['t']==t and z['reachable']];x=np.array([v['g'] for v in y]);target=np.array([v['y'] for v in y])
  result.append(float(np.clip((x@target+.0001)/(x@x+.0001),0,2)))
 return result
class Log:
 def __init__(self,n):self.f=(HERE/n).open('x',encoding='utf8');self.prev=''
 def add(self,k,v):
  row=json.loads(js([self.prev,k,v]));self.f.write(js(row)+'\n');self.f.flush();self.prev=dig(row)
 def end(self):self.f.close();return self.prev
def pairbatch(split,idx,keys,laws,mem,log):
 ss={};records={};rng=random.Random(w.seed('465/donors',split,idx,len(keys)))
 for r,e in keys:
  M,a,qs=broker(r);o=obsrole(r,e,laws[r,e],e=='1',base().rules,True);x=context(o);m=mem.get((r,e))
  z={n:Agent(M,x,m if n!='clear' else None,slopes(),'clear' if n=='clear' else 'adaptive') for n in ('read','sealed','shuffled','clear')}
  ss[r,e]=z
  fp=[dig([s.plan(0),s.bs,s.ww,s.c]) for n,s in z.items() if n!='clear'];assert len(set(fp))==1
  records[r,e]=dict(root=r,e=e,map=a,qmap=qs,inc=role(r,len(a)),entry=m,context=x,admission_bit=o['failure']['bit'] if o['failure'] else None,hashes=fp,rounds=[])
 for t in (0,1):
  plans={};groups={};receipts={};orders={}
  for k,z in ss.items():
   rec=records[k];p={n:s.plan(t) if t==0 or (n!='sealed' and len(s.h)==1) else None for n,s in z.items()};plans[k]=p
   order={n:rec['qmap'][v['q']] if v and v['buy'] and n!='sealed' else None for n,v in p.items()}
   ids=sorted(set([order['read'],order['shuffled']])-{None});orders[k]=(order,ids)
   for q in ids:groups.setdefault(q,[]).append(k)
  log.add('commit_round',[[k,plans[k],orders[k]] for k in keys])
  for k,(order,ids) in orders.items():
   for q in set(ids+[order['clear']])-{None}:receipts[k,q]=job(*k,laws[k],t,q,True)
  donors={}
  for q,ks in groups.items():
   cost=[[rng.random()+10*(k[0]==l[0])+100*(k==l) for l in ks] for k in ks]
   _,idxs=linear_sum_assignment(cost);donors.update({(k,q):ks[j] for k,j in zip(ks,idxs)})
  for k,(order,ids) in orders.items():
   rec=records[k]
   for n,q in order.items():
    if q is not None:
     v=receipts[donors[k,q] if n=='shuffled' else k,q];ss[k][n].accept(plans[k][n]['q'],v['symbol'])
   rec['rounds'].append(dict(plans=plans[k],order=order,union=ids,donor={q:donors[k,q] for q in ids},raw={q:receipts[k,q] for q in set(ids+[order['clear']])-{None}}))
  log.add('receipts',[[k,records[k]['rounds'][-1]['raw']] for k in keys])
 for k,z in ss.items():
  rec=records[k];out={n:s.finish() for n,s in z.items()};assert not out['sealed']['reads'] and out['sealed']['dec']==rec['rounds'][0]['plans']['sealed']['pre']
  for n in ('read','sealed','shuffled'):out[n]['paid']=sum(len(i['union']) for i in rec['rounds'])
  rec['arms']=out
 return records
def panel(args):
 split,idx,rr=args;name=f'{split}_{idx:03d}';log=Log(name+'.jsonl');laws={(r,e):l for r in rr for e,l in zip(('1','A','B'),schedule(r,'pair'))}
 d=pairbatch(split,idx,[(r,'1') for r in rr],laws,{},log);mem={(r,e):copy.deepcopy(d[r,'1']['arms']['read']['mem']) for r in rr for e in ('A','B')}
 keys=list(mem);random.Random(w.seed(name,'mix')).shuffle(keys);d.update(pairbatch(split,idx,keys,laws,mem,log))
 put(name+'.json',dict(rows=list(d.values()),end=log.end()));return name
def flow(args):
 split,idx,rr=args;name=f'{split}_{idx:03d}';log=Log(name+'.jsonl');rows=[]
 for r in rr:
  M,a,qs=broker(r);mem={n:None for n in ('read','static','inherit','clear','ordinary')};rate=.225 if r-roots(split)[0]<80 else .4
  for e,law in enumerate(schedule(r,'s',7,rate)):
   o=obsrole(r,e,law,e==0,base().rules,True);x=context(o);z={n:Agent(M,x,m,slopes(),n) for n,m in mem.items()};cache={};plans=[]
   for t in (0,1):
    pp={n:s.plan(t) for n,s in z.items() if n!='ordinary' and len(s.h)==t};plans.append(pp);log.add('orders',[r,e,t,pp])
    for n,p in pp.items():
     if not p['buy']:continue
     q=p['q'];cq=qs[q]
     if (t,cq) not in cache:cache[t,cq]=job(r,e,law,t,cq,True)
     z[n].accept(q,cache[t,cq]['symbol'])
   out={n:s.finish() for n,s in z.items() if n!='ordinary'}
   s=z['ordinary'];prac=[]
   for t in range(out['read']['paid']):
    aa=np.argsort(-(s.b@M.U),kind='stable')[:2].tolist();log.add('ordinary',[r,e,t,aa]);bits=[]
    for j,i in enumerate(aa):
     v=roll(r,e,2600+2*t+j,law,base().rules[a[i]],full=True);bits.append(v['bit']);s.evidence(M.O[:,i,v['bit']])
    prac.append([aa,bits])
   out['ordinary']=dict(s.finish(),paid=len(prac),practice=prac);out['fixed']=dict(dec=a.index(base().fixed),paid=0)
   for n in mem:mem[n]=out[n]['mem']
   rows.append(dict(root=r,e=e,map=a,qmap=qs,admission_bit=o['failure']['bit'] if o['failure'] else None,plans=plans,arms=out,receipts=[[t,q,h] for (t,q),h in cache.items()]))
 put(name+'.json',dict(rows=rows,end=log.end()));return name

