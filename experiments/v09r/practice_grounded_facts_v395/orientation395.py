"""A factual distribution split into unordered consequences and their assignment to the two actions. No new pseudo outcomes."""
from ports395 import *
from belief395 import UT
from torch import nn
from torch.nn import functional as F
import argparse,time
from concurrent.futures import ProcessPoolExecutor
VARS=('flat_joint','factored_joint','flat_conditional','factored_conditional')
cells=[(b,a,c) for b in range(4) for a in range(4) for c in range(a,4)];difcells=[j for j,(_,a,c) in enumerate(cells) if a!=c];U0=np.array([b*16+a*4+c for b,a,c in cells]);U1=np.array([b*16+c*4+a for b,a,c in cells]);ADD=U0!=U1;CELL=np.array([cells.index((t//16,min((t//4)%4,t%4),max((t//4)%4,t%4))) for t in range(64)]);DIR=np.array([int((t//4)%4>t%4) for t in range(64)]);SW=((np.arange(64)//16)*16+(np.arange(64)%4)*4+(np.arange(64)//4)%4);DIX=np.array([difcells.index(j) if j in difcells else 0 for j in range(40)])
def metadata(data):
 X=data['x'];w=len(XN);ab=np.concatenate((X[:,w:w+14],X[:,w+14:]),0);mu=np.r_[X[:,:w].mean(0),ab.mean(0),ab.mean(0)];sd=np.r_[X[:,:w].std(0),ab.std(0),ab.std(0)]+.2;return mu,sd
def flip(x):
 w=len(XN);return torch.cat((x[:,:w],x[:,w+14:w+28],x[:,w:w+14],-x[:,-1:]),dim=1)
def standardized(x,v,mu,sd):return torch.tensor(np.c_[(x-mu)/sd,v].astype(np.float32))
def make(n,h):return nn.Sequential(nn.Linear(n,64),nn.SiLU(),nn.Linear(64,48),nn.SiLU(),nn.Linear(48,64+h*4))
def factor(m,X,code,H):
 n=len(X);both=m(torch.cat([X,flip(X)]));l,r=both[:n,:64],both[n:,:64];a,b=both[:n,64:].reshape(n,H,4),both[n:,64:].reshape(n,H,4);ft=(a+b[:,:,[2,1,0,3]])/2
 if code=='factored':
  lc=((l[:,:40]+r[:,:40])*.5).log_softmax(-1);lo=(l[:,40:]-r[:,40:])*.5
 else:
  p=((l+r[:,SW])*.5).log_softmax(-1);lc=torch.where(torch.tensor(ADD)[None,:],torch.logaddexp(p[:,U0],p[:,U1]),p[:,U0]);lo=p[:,U1[difcells]]-p[:,U0[difcells]]
 return lc,lo,ft
def joint(lc,lo):
 o=lo[:,DIX[CELL]];ct=lc[:,CELL];sg=torch.where(torch.tensor(DIR)[None,:]>0,1.,-1.);return ct+torch.where(torch.tensor(ADD[CELL])[None,:],F.logsigmoid(o*sg),torch.zeros_like(o))
def dataset(i,k):
 cutoff=next(json.loads(l)['waves'] for l in (ROOT/'run1/practice.jsonl').read_text(encoding='utf8').splitlines() if json.loads(l)['seconds']>=600);d=ROOT/'run1'/str(i);s=arr(ROOT/'inherited_training'/(str(i)+k+'.npz'));vv=[s]
 for n in range(cutoff):
  p=d/f'{n:03}_practice'/(k+'D_observed.npz')
  if p.exists():vv.append(arr(p))
 return {k:np.concatenate([v[k] for v in vv]) for k in s},cutoff
def train(D,C,seed):
 tr=np.flatnonzero(hashcode(D['root'],395631)%5!=0);mu,sd=metadata({k:v[tr] for k,v in D.items()});X=standardized(D['x'],D['v'],mu,sd);T=D['T'];C0=torch.tensor(CELL[T]);I0=torch.tensor(DIX[CELL[T]]);orient=torch.tensor(DIR[T],dtype=torch.float32);valid=torch.tensor(ADD[CELL[T]],dtype=torch.float32);f=D['F'];FT=torch.tensor(np.where(np.isfinite(f),np.sign(np.nan_to_num(f))+1,3).astype(int));active=tr[ADD[CELL[T[tr]]]];assert len(active);ms={};H=f.shape[1];stats={}
 for nm in VARS:
  code,mode=nm.split('_');torch.manual_seed(seed);m=make(X.shape[1],H);opt=torch.optim.AdamW(m.parameters(),lr=.0018,weight_decay=.001);rng=np.random.default_rng(seed+73);obsc=Counter();ls=[]
  for step in range(C['updates']):
   nx=min(len(tr),C['batch']);i=rng.choice(tr,size=nx);j=rng.choice(active if mode=='conditional' else tr,size=nx);idx=np.r_[i,j];cc,od,fe=factor(m,X[idx],code,H);lossC=F.nll_loss(cc[:nx],C0[i]);score=od[nx:][torch.arange(nx),I0[j]];lossO=(F.binary_cross_entropy_with_logits(score,orient[j],reduction='none')*valid[j]).mean();floss=F.cross_entropy(fe[:nx].reshape(-1,4),FT[i].flatten());loss=lossC+lossO+floss;opt.zero_grad();loss.backward();opt.step();ls.append(float(loss.detach()));obsc.update(shared_presentations=nx,direction_presentations=int(valid[j].sum()),direction_slots=nx)
  stats[nm]=dict(obsc,first_loss=float(np.mean(ls[:12])),last_loss=float(np.mean(ls[-12:])),params=sum(p.numel() for p in m.parameters()));ms[nm]=m.eval()
 return ms,mu,sd,H,dict(train_rows=len(tr),directional_distinct_facts=len(active),retained_rows=len(T),fit=stats)
def run(arg):
 i,C,r=arg;w=World(i,C,r);dd=w.d;L=js(LAST/'app1'/str(i)/'library.json');prior={k:init394(i,k)['augmented'] for k in K};models={};param={};ms={};selected={}
 for k in K:
  data,cut=dataset(i,k);m,mu,sd,H,q=train(data,C,C['seed']+i*91+(k=='T'));q['waves_frozen_at_ten']=cut;ms[k]=q;models[k]=m,mu,sd,H;param[k]=dict(m={n:x.state_dict() for n,x in m.items()},mu=mu,sd=sd,H=H)
 put(dd/'fit.json',ms);torch.save(param,dd/'models.pt');cost=Counter()
 for ph,j in [('trial',0)]+[('blind',b) for b in range(C['blind_panels'])]:
  Z,rs,d,up,sc=w.panel(ph,j,None);PC={};VP={};plan={};cost.update(sc)
  for k,z in Z.items():
   v=View(z,L[k],prior[k]);VP[k]=v;m,mu,sd,H=models[k];X=standardized(v.x,v.v,mu,sd);P={};bb={};P['prior']=[max(l,key=p.get) for l,p in zip(v.options,v.val)]
   with torch.no_grad():
    for nm in VARS:
     code=nm.split('_')[0];lc,lo,fe=factor(m[nm],X,code,H);lp=joint(lc,lo);p=lp.exp().numpy();assert np.allclose(p.sum(1),1,atol=2e-6);f0=joint(*factor(m[nm],flip(X[:17]),code,H)[:2]).exp().numpy()[:,SW];assert np.max(np.abs(f0-p[:17]))<2e-5;ds=(p*UT[v.g]).sum(1);P[nm]=v.command(ds)[0].tolist();bb[nm+'_joint']=p;bb[nm+'_unordered']=lc.exp().numpy();bb[nm+'_orientation']=lo.sigmoid().numpy();bb[nm+'_facts']=fe.softmax(-1).numpy()
     if ph=='blind':P[nm+'/selected']=P[nm] if selected[k+'/'+nm] else P['prior']
   npz(d/(k+'_prediction.npz'),**bb);PC[k]=P;plan[k]=dict(commands=P,pairs=v.meta)
  put(d/'frozen_all_before_action.json',plan);obs={}
  with gzip.open(d/'native.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
   cap=Log(f);nt=Native(w,cap)
   for k,z in Z.items():
    v=VP[k];ls=[];tot=Counter()
    for h,opts in enumerate(v.options):
     ref=nt.run(k,z,h,'reference','reference')[0];payload={a:nt.run(k,z,h,'policy','program/'+str(a),v.program[a])[0] for a in opts};ys={a:uof(ref['bit'],q['bit'],z['g'][h]) for a,q in payload.items()};total={nm:ys[acts[h]] for nm,acts in PC[k].items()};ls.append(dict(root=int(z['ids'][h]),ref=ref,plans=payload,realized=total));tot.update(total)
    if ph=='trial':
     for nm in VARS:selected[k+'/'+nm]=tot[nm]>tot['prior']
    obs[k]=ls
   put(d/'real_whole_outcomes.json',obs);put(d/'native_cost.json',dict(episodes=nt.n,steps=nt.steps));cost.update(episodes=nt.n,steps=nt.steps)
  if ph=='trial':put(dd/'accepted_before_new_tasks.json',selected)
 put(dd/'done.json',dict(cost=cost));return i
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');wire=ap.parse_args().wire;s=time.monotonic();C=js(ROOT/'run1/start.json')['cfg'];c=js(ROOT/'orientation_contract.json');C.update(c);C['phases']=c['origins'];r=ROOT/('orient_wire1' if wire else 'orient1');r.mkdir()
 if wire:C.update(sources=[3],updates=16,starts=C['wire_starts'],phases=dict(practice=200,trial=260,blind=240),blind_panels=1,workers=1)
 put(r/'start.json',dict(cfg=C,code=filehash(ROOT/'orientation395.py'),contract=filehash(ROOT/'orientation_contract.json')));ok=False
 try:
  with ProcessPoolExecutor(max_workers=C['workers']) as pp:
   for i in pp.map(run,[(i,C,r) for i in C['sources']]):print('source',i,flush=True)
  ok=True
 finally:put(r/'exit.json',dict(complete=ok,seconds=time.monotonic()-s))
if __name__=='__main__':main()

