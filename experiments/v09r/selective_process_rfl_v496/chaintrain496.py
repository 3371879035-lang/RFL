from ceiling496 import *
from collections import Counter
def extract(h,t):
 rows=[];rng=random.Random(W.seed(h['r'],'training only'))
 if not t:return rows
 hits=Counter();post={};reps=h['repairs']
 for v in t:
  hits.update(v['wins'].keys())
  for i,j in v['wins'].items():post.setdefault(i,Counter()).update(j)
 def draw(Q,win,views):
  ids=list(range(len(Q)))
  if len(ids)<16:return
  for _ in range(views):
   batch=rng.sample(ids,16)
   if win:batch[0]=rng.choice(list(win))
   batch=list(dict.fromkeys(batch+rng.sample(ids,2)))[:16]
   rng.shuffle(batch)
   yield [Q[i] for i in batch],[int(win[i]>0) for i in batch]
 allA=rank(h['o'],active(h['o']))
 IX={a:i for i,a in enumerate(allA)}
 wx=Counter({IX[reps[i][0]]:k for i,k in hits.items()})
 for acts,y in draw(allA,wx,8):rows.append((h['o'],None,[(a,) for a in acts],y))
 for i in (rng.sample(sorted(hits),min(len(hits),6))+rng.sample(range(len(reps)),min(len(reps),2))):
  a,v,b=reps[i]
  for acts,y in draw(b,post.get(i,Counter()),2):rows.append((h['o'],v,[(a,e) for e in acts],y))
 return rows
def more(r):
 h=prepare(r);return (r,extract(h,assess(h)))
if __name__=='__main__':
 check('supp.lock');assert read('gateP.json')['passed']
 p=[(h['r'],extract(h,t)) for h,t in zip(raw('P.plan'),raw('P.grade'))]
 p+=jobs(more,read('extra.json'))
 dump('support.pkl',p);print(len(p),sum(len(b) for _,b in p))
