from ceiling497 import *
from collections import Counter
from coverage497 import collect
def extract(h,t):
 rows=[];rng=random.Random(W.seed(h['r'],'training only'))
 if not t:return rows,[],[]
 hits=Counter();post={};reps=h['repairs']
 for v in t:
  hits.update(v['wins'].keys())
  for i,j in v['wins'].items():post.setdefault(i,Counter()).update(j)
 def draw(Q,win,views):
  ids=list(range(len(Q)))
  if len(ids)<16:return
  for turn in range(views):
   batch=rng.sample(ids,16)
   if win:
    if Q is allA:
     options=[j for j in win if progress[j]==turn%2+1]
     batch[0]=rng.choice(options or list(win))
    else:batch[0]=rng.choice(list(win))
   batch=list(dict.fromkeys(batch+rng.sample(ids,2)))[:16]
   rng.shuffle(batch)
   yield [Q[i] for i in batch],[int(win[i]>0) for i in batch],batch
 allA=rank(h['o'],active(h['o']))
 IX={a:i for i,a in enumerate(allA)}
 wx=Counter({IX[reps[i][0]]:k for i,k in hits.items()})
 progress={IX[a]:v['bit'] for a,v,_ in reps}
 detail=[];ctr=Counter()
 for acts,y,ids in draw(allA,wx,8):
  rows.append((h['o'],None,[(a,) for a in acts],[progress.get(j,0) for j in ids],y))
 for j in rng.sample(sorted(hits),min(len(hits),10)):
  _,obs,cand=reps[j]
  events=[x['wins'].get(j,[]) for x in t]
  for k,n in collect(obs,cand,events,rng):ctr[k]+=n
 for ax in (1,2):
  I=[j for j,(_,v,b) in enumerate(reps) if v['bit']==ax]
  detail.append([ax,len(I),sum(j in hits for j in I)])
 for i in (rng.sample(sorted(hits),min(len(hits),6))+rng.sample(range(len(reps)),min(len(reps),2))):
  a,v,b=reps[i]
  for acts,y,_ in draw(b,post.get(i,Counter()),2):rows.append((h['o'],v,[(a,e) for e in acts],[-1]*16,y))
 return rows,list(ctr.items()),detail
def more(r):
 h=prepare(r);return (r,extract(h,assess(h)))
if __name__=='__main__':
 check('supp.lock');assert read('gateP.json')['passed']
 p=[(h['r'],extract(h,t)) for h,t in zip(raw('P.plan'),raw('P.grade'))]
 p+=jobs(more,read('extra.json'))
 counts=np.zeros((3,10,2),int)
 for _,(_,stats,_) in p:
  for key,n in stats:counts[key]+=n
 table={str(axis):((counts[axis,:,1]+.5)/(counts[axis].sum(1)+1)).tolist() for axis in range(3)}
 put('coverage.json',dict(table=table,counts=counts))
 dump('axes.pkl',[(r,c,d) for r,(_,c,d) in p])
 dump('support.pkl',[(r,rows) for r,(rows,_,_) in p]);print(len(p),sum(len(b[0]) for _,b in p))
