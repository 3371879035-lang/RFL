from ceiling471 import own
"""Disjoint forecasts, learned proposals and conditional oracle. No formal scenarios."""
from dev471 import *
from scipy.optimize import minimize
from scipy.stats import t as student
def calfit(rows):
 l=np.array([x['pre']['logit'] for x in rows]);y=np.array([x['ys'] for x in rows]).mean(1)
 def co(l,t):
  def loss(a):
   v=a[0]+a[1]*l;return (np.logaddexp(0,v)-v*t).mean()+.0005*(a[0]**2+(a[1]-1)**2)
  return minimize(loss,[0,1],bounds=[(-15,15),(0,5)]).x.tolist()
 return dict(coef=[co(a,b) for a,b in zip(l.T,y.T)],freq=((y.sum(0)*4+1)/(4*len(y)+2)).tolist())
def item(arg):
 global model
 r,tag,op=arg
 if 'model' not in globals():model=load(tag+'_rfl.pt')
 c=context(r);b=base(c)
 if op=='cal':
  st=begin(c,model,'rfl',mem0());p=st['pre']['p'];return dict(root=r,pre=st['pre'],ys=[q['y'] for q in four(c,p,5000)])
 f=controlled(c,model,None);p=tuple(f['pre']['p']);rows=[]
 for i,receipt in enumerate(f['pairs']):
  if not repair(*receipt):rows.append([]);continue
  qs={tuple(z['q']) for z in f['rows'][i].values()};qs.update((p[0],*a) for a in regions(f['v'],receipt)+routes(f['v']))
  ls=[]
  for j in range(4):
   t=4000+i*4+j;o,d=[roll(c,t,pg) for pg in (b,p)];rep=repair(o,d);ks={}
   if rep:
    site=o['ev'][0]
    for q in qs:
     if q[1]<0:continue
     z=roll(c,t,q)
     if not z['y'][2] or not 0<=z['routehit']<o['when'][0]:continue
     u=roll(c,t,(b[0],*q[1:]));k=kind([dict(trim(v),bypass=site not in v['path']) for v in (o,d,u,z)])
     if k:ks[q]=k
   ls.append(dict(rep=rep,hits=[[q,k] for q,k in ks.items()],arms={a:ks.get(tuple(z['q']),0) for a,z in f['rows'][i].items()}))
  rows.append(ls)
 return dict(root=r,f=f,rows=rows,ys=[q['y'] for q in four(c,p,5000)])
def pool(args):
 with ProcessPoolExecutor(max_workers=8) as ex:return list(ex.map(item,args,chunksize=1))
def summarize(data,ca):
 ct=Counter();prob=[];obs=[]
 for x in data:
  f=x['f'];c=np.array(ca['coef']);l=np.array(f['pre']['logit']);prob.append(1/(1+np.exp(-np.clip(c[:,0]+c[:,1]*l,-25,25))));obs.append(x['ys']);hits=eligible=False
  for i,ls in enumerate(x['rows']):
   if not ls:continue
   eligible=True;ct['receipts']+=1;wins=Counter()
   for z in ls:
    ct['den']+=1;ct['repro']+=z['rep'];ownhits=[(q,k) for q,k in z['hits'] if own(f,i)(q)];ct['any']+=bool(ownhits)
    for q,k in ownhits:wins[tuple(q)]+=1
    for a,k in z['arms'].items():ct[a]+=bool(k)
    hits|=bool(z['arms']['full'])
   ct['fixed']+=max(wins.values(),default=0)
  ct['hit_roots']+=hits;ct['eligible_roots']+=eligible
 y=np.array(obs);err=((y-np.array(prob)[:,None])**2).mean((0,1));base=((y-np.array(ca['freq']))**2).mean((0,1))
 good=bool(ct['eligible_roots']>=8 and ct['hit_roots']>=2 and ct['fixed']>=.2*ct['repro'] and ct['fixed']>=.1*ct['den'] and ct['full']>max(ct['sealed'],ct['shuffle']) and (base>err).all())
 return dict(counts=dict(ct),brier=err.tolist(),freq_brier=base.tolist(),mechanism_go=good)
def go(tag,off,n):
 put(tag+'_wire.json',[wire(r,load(tag+'_rfl.pt')) for r in roots('wire')])
 ca=pool([(2331*10**12+i,tag,'cal') for i in range(off,off+96)]);put(tag+'_forecastfit.json',ca);cal=calfit(ca);put(tag+'_forecast.json',cal)
 z=pool([(2330*10**12+i,tag,'check') for i in range(off,off+n)]);put(tag+'_panel.json',z);res=summarize(z,cal);put(tag+'_panelstat.json',res);print(res)
if __name__=='__main__':import sys;go(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))

