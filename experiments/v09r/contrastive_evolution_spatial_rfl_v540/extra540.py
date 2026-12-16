"""Equal, extra training-only root budgets. No evaluator data."""
from train540 import *
from functools import lru_cache
import gzip
N=2048
M=224
def group(rep,k):return 30+rep*2+k-1
def policy(folder,rep,k,a):
 key=(folder,rep,k,a)
 if key not in cache:cache[key]=[weights(Path(folder)/f'{rep}{a}{k-1}.npz')]
 return cache[key]
def history(r,o,old,checks):
 c=W.context(r)
 return [packet(o,play(c,0,o),0)]+[packet(old,v,0) for v in checks]
def firstcase(job):
 folder,rep,k,base,i=job;r=root(base,group(rep,k),i,True)
 c=W.context(r);o=W.incumbent(c)
 h=[packet(o,play(c,0,o),0)];Q,_=proposals(h)
 plans={a:choose(policy(folder,rep,k,a),a,h,Q,0) for a in ARMS}
 records={}
 for old in dict.fromkeys(plans.values()):
  checks=[play(c,30+j,old) for j in range(4)]
  info=dict(old=old,checks=[v['y'][2] for v in checks],steps=[v['n'] for v in checks],cases=[])
  records[old]=info
  if sum(info['checks'])<3:continue
  prior=h+[packet(old,v,0) for v in checks]
  for shift in (0,1):
   ctx=W.context(r,0,shift)
   for t in range(60,64):
    v=play(ctx,t,old)
    if not v['y'][2]:break
   else:continue
   def panel(q):return [sum(W.roll(ctx,100+4*j+u,q)['y'][2] for u in range(4)) for j in range(2)]
   a=panel(old);screen=[a]
   if min(a)>=2:label=1
   elif max(a)<=1:
    menu=proposals(prior+[packet(old,v,1)])[0]
    screen.extend(panel(q) for q in menu[1:])
    label=2 if any(x>a[0] and y>a[1] for x,y in screen[1:]) else 3
   else:continue
   info['cases'].append(dict(t=t,receipt=v['y'],env=shift,cls=label,screen=screen))
 return dict(root=r,**{a:records[q] for a,q in plans.items()})
def select(rows,a):
 # Keep distinct B roots first, matched valid counterfactuals first within the other strata.
 pairs={};g={1:[],2:[],3:[]}
 for item in rows:
  r=item['root'];cases=item[a]['cases']
  if len({v['cls']==1 for v in cases})==2:pairs[r]=True
  for v in cases:g[v['cls']].append((r,v))
 selected=[]
 def take(t,n):
  for r,v in sorted(g[t],key=lambda x:(x[0] not in pairs,x[0])):
   if n<=0:break
   if (r,v) in selected or any(x==r and y['cls']==t for x,y in selected):continue
   selected.append((r,v));n-=1
 take(2,96);take(1,64);take(3,M-len(selected))
 for t in (2,1):take(t,M-len(selected))
 assert len(selected)==M
 index={x['root']:x[a] for x in rows}
 return [(r,index[r]['old'],v) for r,v in selected]
def teach(job):
 folder,rep,k,a,r,old,v=job
 ctx=W.context(r,0,v['env']);c=W.context(r);o=W.incumbent(c);old=tuple(old)
 h=history(r,o,old,[play(c,30+j,old) for j in range(4)])
 obs=play(ctx,v['t'],old);assert obs['y']==v['receipt'] and not obs['y'][2]
 h.append(packet(old,obs,1));Q=proposals(h)[0]
 x,l,y,final,pre,links=data((h,Q,1),policy(folder,rep,k,a),a,ctx,1000,None)
 return (x,l,y,pre,v['cls'],links),[r,v['env'],v['cls'],Q,final]
def augment(pool,out,rep,k,base,pack):
 jobs=[(str(out),rep,k,base,i) for i in range(N)]
 rows=list(pool.map(firstcase,jobs,chunksize=5))
 with gzip.open(out/f'screen{rep}{k}.gz','xt') as f:
  for r in rows:f.write(json.dumps(r,separators=(',',':'))+'\n')
 for a in ARMS:
  selected=select(rows,a)
  jobs=[(str(out),rep,k,a,*v) for v in selected]
  with gzip.open(out/f'extra{rep}{a}{k}.gz','xt') as f:
   for data0,log in pool.map(teach,jobs,chunksize=2):
    pack[a].append(data0);f.write(json.dumps(log,separators=(',',':'))+'\n')
  stamp('extra',rep,k,a,np.bincount([v[-1]['cls'] for v in selected],minlength=4))
