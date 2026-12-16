"""One streaming execution per randomized arm; the paired auditor acts after the learner sessions."""
from field391 import *
from agent391 import Actor
from read391 import write
from concurrent.futures import ProcessPoolExecutor
from scipy.optimize import linprog
import argparse,time
AR=('B','O','L')
def signed(b,z,g):return -1 if b&~z else int(bool(z&~b&g))
def transport(pb,pz,g):
 pb=np.asarray(pb,float)/sum(pb);pz=np.asarray(pz,float)/sum(pz);c=np.array([signed(b,z,g) for b in range(4) for z in range(4)]);a=np.tile(np.eye(4),(1,4));b=np.repeat(np.eye(4),4,axis=1);eq=np.r_[a,b];rhs=np.r_[pz,pb]
 l=linprog(c,A_eq=eq,b_eq=rhs,bounds=(0,None),method='highs');u=linprog(-c,A_eq=eq,b_eq=rhs,bounds=(0,None),method='highs');assert l.success and u.success;return [float(l.fun),float(-u.fun)]
def session(study,root,ky,ctx,actor,emit):
 s=study.s;ep=B.p.Port(*s.native_args(int(root)),when=-1,move=None);O=[];Q=[];A=[];cmds=[];receipts=[]
 def show():o,nom=ep.public();return [*o,int(nom)]
 def step(j,request):
  nom=O[-1][-1];q=int(nom if request<0 else request);ep.when=j;ep.move=None if q==nom else q;ep.step();ac=int(ep.receipt['executed']);assert ep.receipt['submitted']==q;Q.append(q);A.append(ac)
 for j,u in enumerate(ky[1:]):O.append(show());step(j,int(u))
 O.append(show());assert len(O)==4 and O==ctx['O'] and Q==ctx['Q'] and A==ctx['A']
 (cmd,fixed),pend=actor.begin(O,Q,A,ctx['ab'],ctx['g'],ctx['case'],ctx['belief']);emit(['before3',cmd,fixed,O[-1]]);step(3,cmd);cmds.append(cmd);receipts.append([Q[-1],A[-1]])
 if ep.live:
  o4=show();r=actor.after(pend,o4,Q[-1],A[-1]);emit(['before4',Q[-1],A[-1],o4,r]);O.append(o4);step(4,r);cmds.append(r);receipts.append([Q[-1],A[-1]])
 else:emit(['ended_after3',Q[-1],A[-1]])
 te=ep.finish();bits=int(te.result);emit(['terminal',bits,len(te.trace),receipts[-1]])
 return dict(bits=bits,steps=len(te.trace),commands=cmds,receipts=receipts)
def per(args):
 i,src,r,c=args;B.setup_cpu();torch.set_num_threads(1);study=Study391(i,c,r);s=study.s;d=s.d;f=read(src/str(i)/'frozen.json');sites,P,up=s.public_sites('blind',0);dd=d/'000_blind';tbl={};sealed={};cost=Counter();cost.update({'up_'+k:v for k,v in up.items()})
 for kk,k in enumerate(K):
  z=sites[k];ab,ca,pr=study.candidates(k,z);g=z['g'];n=len(g);rr=np.random.default_rng(c['lottery']+i*1769+kk*4471);idx=rr.permutation(n);held=np.zeros(n,bool);held[idx[:(n+3)//4]]=True;assignment=np.zeros(n,int)
  for v in np.unique(g):
   ix=rr.permutation(np.flatnonzero(g==v));assignment[ix]=np.arange(len(ix))%3
  acts={'B':Actor(None,0),'O':Actor(Program.load(f[k]['current_open']),1),'L':Actor(Program.load(f[k]['current_live']),1)}
  sealed.update({k+'_root':z['ids'],k+'_goal':g,k+'_arm':assignment,k+'_audit':held,k+'_first_menu':ab,k+'_frozen_belief':pr[:,0,-6:]});tbl[k]=z,ab,ca,pr,held,assignment,acts
 dump(dd/'assignment_before_native.npz',sealed);marg=defaultdict(lambda:np.zeros(4,int));paired=defaultdict(list);factual={};examples={}
 def run(k,h,arm,trace):
  z,ab,ca,pr,*rest=tbl[k];ctx=dict(O=z['O'][h],Q=z['Q'][h],A=z['A'][h],ab=ab[h],g=int(z['g'][h]),case=bool(ca[h]),belief=pr[h,0,-6:]);root=int(z['ids'][h]);tag=[k,root,arm]
  def emit(v):
   if trace is not None:trace.write(json.dumps(tag+v,separators=(',',':'))+'\n')
  return session(study,root,z['ky'][h],ctx,rest[-1][arm],emit)
 with gzip.open(dd/'actor_stream.jsonl.gz','xt',encoding='utf8',compresslevel=1) as trace:
  for k,(z,ab,ca,pr,au,asgn,actors) in tbl.items():
   for h,b in enumerate(asgn):
    ar=AR[b];v=run(k,h,ar,trace);factual[k,h]=v;marg[k,int(z['g'][h]),ar][v['bits']]+=1;cost['actor_sessions']+=1;cost['actor_steps']+=v['steps'];cost['actor_fourth_opportunities']+=len(v['commands'])==2
 with gzip.open(dd/'external_audit.jsonl.gz','xt',encoding='utf8',compresslevel=1) as out:
  for k,(z,ab,ca,pr,au,asgn,actors) in tbl.items():
   for h0 in np.flatnonzero(au):
    h=int(h0);a=AR[asgn[h]];g=int(z['g'][h]);vv={a:factual[k,h]}
    for p in AR:
     if p==a:continue
     vv[p]=run(k,h,p,None);cost['external_sessions']+=1;cost['external_steps']+=vv[p]['steps']
    assert vv['O']['commands'][0]==vv['L']['commands'][0] and vv['O']['receipts'][0]==vv['L']['receipts'][0] and len(vv['O']['commands'])==len(vv['L']['commands']);bs=[vv[p]['bits'] for p in AR];paired[k,g].append(bs);rec=dict(k=k,root=int(z['ids'][h]),g=g,actor=a,branches=vv);out.write(json.dumps(rec,separators=(',',':'))+'\n')
    su=signed(bs[0],bs[2],g)-signed(bs[0],bs[1],g)
    if su:examples.setdefault(k+('/advantage' if su>0 else '/disadvantage'),rec)
 s.free(P);rows=[]
 for k in K:
  for g in (1,2):
   for mode in ('single','linked'):
    e=np.array(paired[k,g],int).reshape(-1,3)
    counts=np.stack([marg[k,g,v] for v in AR]) if mode=='single' else np.stack([np.bincount(e[:,j],minlength=4) for j in range(3)])
    if counts.sum(1).min()==0:continue
    bounds={nm:transport(counts[0],counts[j],g) for j,nm in ((1,'O'),(2,'L'))};bounds['L-O']=[bounds['L'][0]-bounds['O'][1],bounds['L'][1]-bounds['O'][0]];actual=None
    if mode=='linked':
     raw=np.array([[signed(a,b,g),signed(a,c,g)] for a,b,c in e]);actual=dict(O=float(raw[:,0].mean()),L=float(raw[:,1].mean()));actual['L-O']=actual['L']-actual['O']
     for nm,(l,u) in bounds.items():assert l-1e-8<=actual[nm]<=u+1e-8
    rows.append(dict(i=i,k=k,goal=g,mode=mode,counts=counts.tolist(),n=int(counts.sum() if mode=='single' else len(e)),bounds=bounds,actual=actual))
 v=dict(cost=cost,rows=rows,examples=examples);write(d/'stream_result.json',v);return v
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');w=ap.parse_args().wire;src=E/('wire1' if w else 'run1');assert read(src/'exit.json')['complete'];cfg=read(src/'start.json')['cfg'];cfg.update(phases=dict(practice=240,trial=240,blind=(240 if w else 1200)),starts=dict(practice=1605000000,trial=1607000000,blind=1611000000 if w else 1601000000),lottery=39199421 if w else 39199615);r=E/('stream_wire1' if w else 'stream1');r.mkdir();ok=False;t=time.monotonic();save(r/'start.json',dict(cfg=cfg,pins=B.pin([E/'agent391.py',E/'HELD_DIAGNOSTICS.md',Path(__file__),src/'train_end.json'])));rr=[];co=Counter();ex={}
 try:
  with ProcessPoolExecutor(max_workers=min(4,len(cfg['sources']))) as pp:
   for v in pp.map(per,[(i,src,r,cfg) for i in cfg['sources']]):
    rr.extend(v['rows']);co.update(v['cost'])
    for k,x in v['examples'].items():ex.setdefault(k,x)
  ag={}
  for k in K:
   for md in ('single','linked'):
    row=[z for z in rr if z['k']==k and z['mode']==md];n=sum(z['n'] for z in row)
    if not n:continue
    av=lambda fn:float(sum(z['n']*fn(z) for z in row)/n)
    ag[k+'/'+md]=dict(n=n,cells=len(row),bounds={p:[av(lambda z:z['bounds'][p][j]) for j in (0,1)] for p in ('L','O','L-O')},actual={p:av(lambda z:z['actual'][p]) for p in ('L','O','L-O')} if md=='linked' else None)
  save(r/'summary.json',dict(cost=co,cells=rr,weighted=ag,examples=ex));ok=True
 finally:save(r/'exit.json',dict(complete=ok,seconds=time.monotonic()-t))
if __name__=='__main__':main()
