"""Which full candidate to try: on the same failed task vs same amount of actual practice spread over comparable failures."""
from app_world394 import basis
from app_net394 import pred
from world394 import *
from concurrent.futures import ProcessPoolExecutor
from torch import nn
import argparse
NAMES=('prior','paired','distributed')
def architecture(dim):return nn.Sequential(nn.Linear(dim,40),nn.SiLU(),nn.Linear(40,24),nn.SiLU(),nn.Linear(24,3))
def yof(b,z,g):return -1 if int(b)&~int(z) else int(bool(int(z)&~int(b)&int(g)))
def init(i,k):
 f=torch.load(E/'app1'/str(i)/(k+'_models.pt'),weights_only=True,map_location='cpu');M={}
 for nm in ('pooled','augmented'):
  st=f[nm];x=architecture(len(st['mean']));x.load_state_dict(st['weights']);M[nm]=dict(net=x,mu=st['mean'].numpy(),sd=st['std'].numpy())
 return M
def learn(rows,P,steps,seed):
 torch.manual_seed(seed);dim=len(P['mu']);model=nn.Sequential(nn.Linear(dim,24),nn.SiLU(),nn.Linear(24,1));nn.init.zeros_(model[-1].weight);nn.init.zeros_(model[-1].bias)
 sums=Counter(contrasts=len(rows),different=sum(a[-1]!=0 for a in rows),positive=sum(a[-1]>0 for a in rows),negative=sum(a[-1]<0 for a in rows),updates=0)
 if not rows:return model,sums
 xa=np.stack([t[0] for t in rows]);xb=np.stack([t[1] for t in rows]);offset=torch.tensor([t[2] for t in rows],dtype=torch.float32);target=torch.tensor([t[3] for t in rows],dtype=torch.float32);aa=torch.tensor((xa-P['mu'])/P['sd']);bb=torch.tensor((xb-P['mu'])/P['sd']);rng=np.random.default_rng(seed);opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001);ls=[]
 for s in range(steps):
  ix=rng.integers(len(target),size=min(64,len(target)));fit=offset[ix]+model(aa[ix])[:,0]-model(bb[ix])[:,0];loss=nn.functional.smooth_l1_loss(fit,target[ix],beta=.5);opt.zero_grad();loss.backward();opt.step();ls.append(float(loss.detach()))
 sums.update(updates=steps);return model,dict(sums,first_loss=float(np.mean(ls[:12])),last_loss=float(np.mean(ls[-12:])))
def one(arg):
 i,c,r=arg;W=World(i,c,r);d0=W.d;lib=js(E/'app1'/str(i)/'library.json');M={k:init(i,k) for k in K};hist={(k,n):[] for k in K for n in NAMES[1:]};models={};sums=defaultdict(lambda:defaultdict(Counter));cost=Counter();adopt={};examples={}
 for ph,j in [('practice',n) for n in range(c['train_panels'])]+[('trial',0)]+[('blind',n) for n in range(c['blind_panels'])]:
  if ph=='trial':
   detail={};weights={}
   for (k,n),rows in hist.items():
    m,det=learn(rows,M[k]['augmented'],c['steps'],c['duelseed']+811*i+(k=='T'));models[k,n]=m;detail[k+'/'+n]=det;weights[k+'/'+n]=m.state_dict()
   put(d0/'fit.json',detail);torch.save(weights,d0/'duel_models.pt')
  Q,rs,d,up,sc=W.panel(ph,j,None);plans={};allz={};original={};schedule={};evidence={};summary={};rng=np.random.default_rng(c['duelseed']+9913*i+j*133+{'practice':0,'trial':43001,'blind':67009}[ph]);cost.update(sc)
  for k,z in Q.items():
   ret,raw,ops,ix,pair,x=basis(z,lib[k]);v={n:pred(M[k][n],x)[:,0] for n in ('pooled','augmented')};V=v['augmented'];cmds={};id0={};f0=np.asarray((x-M[k]['augmented']['mu'])/M[k]['augmented']['sd'],np.float32)
   if ph!='practice':
    with torch.no_grad():
     for n in NAMES[1:]:v[n]=V+models[k,n](torch.tensor(f0))[:,0].numpy()
   for h in range(len(z['ids'])):
    I=ix.get(h,[]);order=sorted(I,key=lambda a:-V[a]);B=max(I,key=lambda a:v['pooled'][a]) if I else None;A=order[0] if I else None
    if I:
     cand=[A]+([B if B!=A else order[1]] if len(I)>1 else []);edit=bool(V[A]>0);pairids=[int(pair[t,1]) for t in cand];id0[h]={int(pair[t,1]):int(t) for t in cand};rank=dict(prior=pairids[0]);preds=dict(prior=[float(V[t]) for t in cand]);cmd=dict(prior=rank['prior'] if edit else -1)
     if ph!='practice':
      for n in NAMES[1:]:pr=[float(v[n][t]) for t in cand];rank[n]=pairids[int(np.argmax(pr))];preds[n]=pr;cmd[n]=rank[n] if edit else -1
    else:edit=False;pairids=[];rank={n:-1 for n in (NAMES if ph!='practice' else ['prior'])};cmd=dict(rank);preds={};id0[h]={}
    cmds[h]=dict(root=int(z['ids'][h]),set=pairids,edit=edit,rank=rank,cmd=cmd,forecast=preds)
   plans[k]=cmds;allz[k]=(ret,ops,x,id0,V)
  put(d/'choices_before_ordinary.json',plans)
  with gzip.open(d/'native.jsonl.gz','xt',encoding='utf8',compresslevel=1) as log:
   native=Native(W,log)
   for k,z in Q.items():
    ret,ops,x,id0,V=allz[k];base=[];pairs=defaultdict(list)
    for h in range(len(z['ids'])):
     a=native.run(k,z,h,'policy','base',ret)[0];b=native.run(k,z,h,'reference','reference')[0];goal=int(z['g'][h]);F=not bool(a['bit']&goal);base.append(dict(old=a,B=b,f=F,y=yof(b['bit'],a['bit'],goal)))
     pairids=plans[k][h]['set']
     if ph=='practice' and F and len(pairids)==2:pairs[tuple(sorted(pairids))].append(h)
    original[k]=base;blocks=[]
    for options,hs in pairs.items():
     hh=rng.permutation(hs).tolist()
     for u,vh in zip(hh[::2],hh[1::2]):
      aa,bb=options if rng.random()<.5 else options[::-1];blocks.append(dict(same=u,twin=vh,a=aa,b=bb))
    if len(blocks)>c['max_blocks']:blocks=[blocks[t] for t in rng.choice(len(blocks),c['max_blocks'],replace=False)]
    schedule[k]=blocks
   put(d/'ordinary.json',original);put(d/'paid_before_comparison.json',schedule)
   for k,z in Q.items():
    ret,ops,x,id0,V=allz[k];base=original[k];ex={}
    def test(h,a):
     ss=(h,a)
     if ss not in ex:
      p=native.run(k,z,h,'policy','actual/'+str(a),ops[a])[0];dy=yof(base[h]['B']['bit'],p['bit'],z['g'][h])-base[h]['y'];ex[ss]=(dy,p)
     return ex[ss]
    if ph=='practice':
     for block in schedule[k]:
      h,t,a,b=[block[n] for n in ('same','twin','a','b')];d1,e=test(h,a)
      for n,at in [('paired',h),('distributed',t)]:
       d2,e2=test(at,b);ia=id0[h][a];ib=id0[at][b];hist[k,n].append((x[ia],x[ib],float(V[ia]-V[ib]),d1-d2));ss=sums[ph][k+'/'+n];ss.update(blocks=1,candidate_attempts=2,extra_steps=e['steps']+e2['steps'],nonzero_contrast=int(d1!=d2),both_anchors_failed=int(base[h]['f'] and base[at]['f']))
    else:
     for h,P0 in plans[k].items():
      truth={a:test(h,a)[0] for a in P0['set']};truth[-1]=0;opp=max(truth.values())>0;ds=[truth[a] for a in P0['set']];dist=len(ds)==2 and max(ds)!=min(ds);pr0=truth[P0['cmd']['prior']]
      for n in NAMES:
       ns=k+'/'+n;rank=P0['rank'][n];sel=P0['cmd'][n];dd=truth[sel];better=bool(dist and truth[rank]==max(ds));q=sums[ph][ns];q.update(n=1,two=int(len(ds)==2),distinguishable=int(dist),better_rank=int(better),rank_changed=int(rank!=P0['rank']['prior']),attempt=int(sel>=0),selected_change=int(sel!=P0['cmd']['prior']),help_vs_base=int(dd>0),harm_vs_base=int(dd<0),net_vs_base=dd,help_vs_prior=int(dd>pr0),harm_vs_prior=int(dd<pr0),net_vs_prior=dd-pr0,actual_opportunity=int(opp))
       if ph=='blind' and n!='prior':
        gain=(dd-pr0) if adopt[ns] else 0;q=sums['deployed'][ns];q.update(n=1,help=int(gain>0),harm=int(gain<0),net_vs_prior=gain,net_vs_base=pr0+gain)
        nm=ns+('/corrected' if dd>pr0 else '/misled' if dd<pr0 else '/tie')
        if dd!=pr0 and nm not in examples:examples[nm]=dict(h=h,panel=j,decision=P0,base=base[h],actual={a:ex[h,a] for a in P0['set']})
    evidence[k]=[[h,a,dy,ep] for (h,a),(dy,ep) in ex.items()]
   put(d/'actual_comparisons.json',evidence);put(d/'environment_cost.json',dict(episodes=native.n,steps=native.steps));cost.update(episodes=native.n,steps=native.steps)
  if ph=='trial':
   adopt={nm:q['net_vs_prior']>0 for nm,q in sums['trial'].items()};put(d0/'adopt_before_new_tasks.json',adopt)
 put(d0/'summary.json',dict(source=i,measured=sums,actual_cost=cost,adoption=adopt,examples=examples));return i
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');w=ap.parse_args().wire;s=time.monotonic();q=js(E/'duel_contract.json');c=js(E/'app1/start.json')['cfg'];c.update(sources=q['sources'],starts=q['start'],train_panels=q['train_panels'],max_blocks=q['max_blocks'],phases=q['phase_sizes'],blind_panels=q['blind_panels'],steps=q['steps'],duelseed=q['seed'],workers=q['workers']);r=E/('duel_wire1' if w else 'duel1');r.mkdir()
 if w:c.update(sources=[2],starts=q['wire'],train_panels=2,max_blocks=6,phases=dict(practice=300,trial=300,blind=300),blind_panels=1,workers=1,steps=24)
 put(r/'start.json',dict(cfg=c,pins={f:filehash(E/f) for f in ('duel394.py','duel_contract.json','app_world394.py','app_net394.py','world394.py')}));ok=False
 try:
  with ProcessPoolExecutor(max_workers=c['workers']) as pp:
   for s0 in pp.map(one,[(i,c,r) for i in c['sources']]):print('source',s0,flush=True)
  ok=True
 finally:put(r/'exit.json',dict(complete=ok,wall_seconds=time.monotonic()-s))
if __name__=='__main__':main()

