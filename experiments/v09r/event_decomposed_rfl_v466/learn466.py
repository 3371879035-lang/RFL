import time,copy,random
from concurrent.futures import ProcessPoolExecutor
from native466 import *
from model466 import *
K=12
def options(v,parent,ans,mem):
 tab=proposals(v,parent)
 return list(tab.items())
def decide(net,v,parent,ans=None,mem=None):
 opts=options(v,parent,ans,mem or {})
 sc,pr=predict(net,v,parent,ans,mem or {},opts);j=int(sc.argmax());pg,(op,t)=opts[j]
 return dict(pg=pg,op=op,pointer=t,pred=pr[j].tolist())
def remember(p,pair,held):
 return dict(tested=p,held=held,facts=receipt(pair).tolist(),scope=[pair[0]['state'][0][i] for i in (0,1,3)])
def utility(z):return int(z['bit']==3)
def evidence(a,b):
 return sum((int(bool(b['bit']&m))-int(bool(a['bit']&m)))*(1 if firstloss(a,m)!=None else .5) for m in (1,2))*.40
def target(a,b,pg):
 return utility(b)+evidence(a,b)-.008*len(pg)
def collect(r):
 g=rng(r,'collect');items=[];steps=0;mem={};held=()
 for e,law in enumerate(n.schedule(r,'s',2)):
  v=run(spec(r,e,0,law),r,held);steps+=len(v['state']);parent=held;ans=None
  for turn in (1,2):
   tab=proposals(v,parent);keys=[parent]+g.sample([p for p in tab if p!=parent],K-1)
   opts=[(p,tab[p]) for p in keys];s=spec(r,e,100+turn,law)
   old=run(s,r,held);outs=[run(s,r,p) for p in keys];steps+=len(old['state'])+sum(len(o['state']) for o in outs)
   items.append((*inputs(v,parent,ans,mem),*features(opts),np.array([labels(o) for o in outs],'i8'),np.array([target(old,o,p) for p,o in zip(keys,outs)],'f'),np.array([utility(o) for o in outs],'f')))
   # Explore viable evidence as well as failures with known sampling support.
   local=[i for i in range(1,K) if repaired(old,outs[i])]
   j=g.choice(local) if local and g.random()<.5 else g.randrange(K)
   p=keys[j];ans=(old,outs[j]);parent=p
   if turn==2:
    if utility(ans[1])>utility(ans[0]):held=p
    mem=remember(p,ans,held)
 return items,steps
def train(short,workers=4):
 torch.manual_seed(466);a=Net();b=copy.deepcopy(a)
 if not short:
  for net,k in ((a,'rfl'),(b,'ordinary')):net.load_state_dict(torch.load(D/('short_'+k+'.pt'),weights_only=True))
 optim=[torch.optim.AdamW(net.parameters(),lr=.001) for net in (a,b)]
 def save(prefix):
  for k,net in [('rfl',a),('ordinary',b)]:torch.save(net.state_dict(),D/(prefix+'_'+k+'.pt'))
 split='short' if short else 'train';rs=list(roots(split));g=rng(split,'batch');bank=[];hist=np.zeros((3,4),'i8');steps=0;nr=0;updates=0;mid=None
 start=time.monotonic()
 with ProcessPoolExecutor(max_workers=workers) as ex:
  while True:
   batch=rs[nr:nr+(128 if short else 16)]
   for rows,cost in ex.map(collect,batch,chunksize=4):
    bank.extend(rows);steps+=cost
    for row in rows:
     for i in range(3):hist[i]+=np.bincount(row[4][:,i],minlength=4)
   nr+=len(batch);bank=bank[-8192:]
   for _ in range(480 if short else 36):
    ix=g.choices(bank,k=24)
    for net,opt,k in zip((a,b),optim,('rfl','ordinary')):optimize(net,opt,ix,k)
    updates+=1
   elapsed=time.monotonic()-start
   if not short and mid is None and elapsed>=900:save('mid');mid=dict(seconds=elapsed,roots=nr,steps=steps,updates=updates)
   if short or elapsed>=1800:break
 save(split);put(split+'_training.json',dict(roots=nr,steps_per_arm=steps,updates_per_arm=updates,params=sum(p.numel() for p in a.parameters()),frequency=(hist/hist.sum(1)[:,None]).tolist(),mid=mid,seconds=time.monotonic()-start))
def loadnet(k):
 model=Net();model.load_state_dict(torch.load(D/(k+'.pt'),weights_only=True));return model.eval()

