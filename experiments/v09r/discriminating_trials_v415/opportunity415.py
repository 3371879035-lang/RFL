from shared415 import *
from raw414 import load
from actor415 import InquiryNet,pairchoice
from audit415 import kvec
def info_plan(p,V):
 m=len(p);means=(V*p[:,None,:]).sum(2);best=means.argmax(1);diff=V-V[np.arange(m),best][:,None,:];incs=(np.maximum(diff,0)*p[:,None,:]).sum(2);incs[np.arange(m),best]=-np.inf
 peak=incs.max();where=np.argwhere(incs==peak);a,b=map(int,where[np.argmax([means[i,best[i]]+peak for i,j in where])]);j=int(best[a]);return dict(a=a,pre=j,other=b,route=np.where(diff[a,b]>0,b,j),information=float(incs[a,b]))
def kmenu(q,uq,a,ua,ub):
 ids=np.arange(len(ub));ts=ua+(a==q)*uq;ns=1+int(a==q);tb=ub+(ids==q)*uq;nb=1+(ids==q);return np.where(ids==a,np.where(ts+ub>0,a,-1),np.where((tb>0)&(tb*ns>ts*nb),ids,np.where(ts>0,a,-1)))
def discovery(q,uq,S,du,M,g1,g2,chosen):
 top=None;strength=0.;tested=0;nom=False;nomcheck=False
 for a in range(M):
  if S[0,a]==S[1,a]:continue
  k0=kmenu(q,uq,a,du[0,a],du[2]);k1=kmenu(q,uq,a,du[1,a],du[2]);v0=g1[k0];v1=g1[k1];margin=np.minimum(v0[:,None]-v0[None,:],v1[None,:]-v1[:,None])
  j,b=np.unravel_index(np.argmax(margin),margin.shape);d=margin[j,b]
  if d>0:tested+=1
  if d>strength:strength=d;top=(int(a),int(j),int(b))
  if a==chosen['a']:
   j,b=chosen['pre'],chosen['other']
   if max(margin[j,b],margin[b,j])>0:
    if margin[b,j]>0:b,j=j,b
    nom=True;z0=g2[kmenu(q,uq,a,du[0,a],du[3])];z1=g2[kmenu(q,uq,a,du[1,a],du[3])];nomcheck=bool(z0[j]>z0[b] and z1[j]<z1[b])
 verified=False
 if top:
  a,j,b=top;z0=g2[kmenu(q,uq,a,du[0,a],du[3])];z1=g2[kmenu(q,uq,a,du[1,a],du[3])];verified=bool(z0[j]>z0[b] and z1[j]<z1[b])
 return dict(any_first_pair=top is not None,replicated_first_pair=verified,chosen_pair_discovery=nom,chosen_pair_replicated=nomcheck,n_roots=1,n_probe_candidates_discovered=tested)
def score(q,uq,f,S,U,mu):
 a,pre,b=f['a'],f['pre'],f['other'];routes=np.asarray(f['route'])[S[:,a]]==b;tot=Counter()
 for t in range(4):
  for u in range(4):
   if t==u:continue
   k0=int(kvec(q,uq,a,U[t,a],pre,U[u,pre]));k1=int(kvec(q,uq,a,U[t,a],b,U[u,b]));v0=mu[k0];v1=mu[k1];dx=v1-v0;sh=np.mean([routes[h] for h in range(4) if h not in (t,u)])
   tot.update(after=(v1 if routes[t] else v0)/12,pre=v0/12,actual_minus_pre=routes[t]*dx/12,actual_minus_sham=(float(routes[t])-sh)*dx/12,abs_diff=abs(dx)/12,informative=float(dx!=0)/12,route_change=float(routes[t])/12)
 tot.update(n=1,any_route_variation=bool(routes.any() and not routes.all()),forecast_gain=float(f['information']));return tot
def worker(arg):
 i,wire=arg;d=ROOT/('wire_practice' if wire else 'practice1');models={tag:InquiryNet(ROOT/('wire_fit' if wire else 'fit1')/(tag+'.npz')) for tag in ('short','long')};acc={nm:Counter() for nm in ('short_total','short_info','long_total','long_info')};wc=Counter();who=Counter()
 for dp in sorted((d/'capture'/str(i)).glob('*_practice')):
  w=int(dp.name.split('_')[0])
  if not wire and w not in (5,11):continue
  R,_,_=load(dp)
  for k in 'UT':
   for r in read(dp/(k+'_cases.json')):
    if 'q' not in r:continue
    q=r['q'];oq=r['first_test']['y'][str(q)];tr=R[k,r['first'][0]][0][9];ps=programs(r['opts']);m=len(ps);ctx,x=encode(tr,r['g'],r['opts'],ps);tours=r['teaching'];S=np.array([[symbol(z['y'][str(j)]) for j in range(m)] for z in tours[:4]]);U=DU[S];values=np.array([[z['y'][str(j)][1] for j in range(m)]+[0] for z in tours[4:]]);mu=values.mean(0);base=None
    for tag,N in models.items():
     p,V=N.values(ctx,x,q,symbol(oq));f=pairchoice(p,V);g=info_plan(p,V);acc[tag+'_total'].update(score(q,oq[1],f,S,U,mu));acc[tag+'_info'].update(score(q,oq[1],g,S,U,mu));who[tag+'_changed_A']+=f['a']!=g['a']
     if tag=='long':base=f
    wc.update(discovery(q,oq[1],S,U,m,values[:2].mean(0),values[2:].mean(0),base))
 return dict(i=i,metrics=acc,witness=wc,choice=who)
if __name__=='__main__':
 wire=sys.argv[1]=='wire';ids=[0] if wire else list(range(8));fit=ROOT/('wire_fit' if wire else 'fit1');assert read(fit/'exit.json')['complete'];directory=ROOT/('wire_opportunity' if wire else 'opportunity1');directory.mkdir()
 with ProcessPoolExecutor(len(ids)) as ex:rows=list(ex.map(worker,[(i,wire) for i in ids]))
 groups={nm:Counter() for nm in rows[0]['metrics']};w=Counter();c=Counter()
 for r in rows:
  for nm,g in groups.items():g.update(r['metrics'][nm])
  w.update(r['witness']);c.update(r['choice'])
 dump(directory/'result.json',dict(complete=True,fit=sha(fit/'exit.json'),plan=sha(ROOT/'OPPORTUNITY.md'),source=sha(ROOT/'opportunity415.py'),metrics=groups,witness=w,choice=c,raw=rows));print(w)

