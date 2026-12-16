from questions446 import *
from gates446b import value,inputs
import factual_world446 as fresh
def covars(X,E):
 # Low-dimensional summary shared across roots; no ID, reward label or unbought reading.
 seen=E[0,0];status=E[0,1];mag=np.sqrt(np.mean(E[:,2:]**2,axis=0));P=X[0];D=X[1]-P
 return np.r_[1.,P[3],P[4],P[10],seen],np.r_[1.,status,mag[0],mag[1],mag[-1],D[10]]
def greedy(theta,buyer,X,E,same,valid):
 p,e=covars(X,E);gp=float(value(buyer[0],inputs(X,E,0)));de=0. if same else float(value(buyer[1],inputs(X,E,1)));a=gp+theta[:len(p)]@p;v=de+theta[len(p):]@e;opt=[0,1,2] if valid and not same else [0,1] if valid else [0];s=[0.,a,a+v];j=max(opt,key=lambda k:s[k]);return int(j),opt,np.asarray([gp,de]),np.asarray([a,v]),p,e
def first(d,src,atlas,cc,ids,h,I,pol):
 cz,cp=d.get(12,COMMON);hh=h.read(COMMON,cz);co=Composer(hh,I,cp,cc);oq,_,nv=Splan(hh,I,cp);qr=oldq(co,src['r'],atlas,ids,nv,cz,pol);fr=cert1(qr,I);d.note('first_signed',[qr.cert(),fr]);f,hf,lev,sz=d.investigate('first',12,hh,I,cp,oq,qr,'forced')
 if lev:
  s,z=sz;c=2*s+z;v=f[2];last=d.wholes[14,fullq(I,v)][0];rec=dict(context=dict(inc=I,nominee=v,antagonists=qr.co.ab,actual_process=sz,hypothesis_process_forecasts=qr.s.jh),before_whole=dict(predicted_delta=fr['mean'][c],predicted_p_keep=fr['pkeep'][c]),after_whole=dict(observed_delta=int(sg(I,v)*VAL[last]),retained=int(f[0]==v)));E=memory(rec,fr['reading_p'])
 else:E=memory(None,None)
 d.note('earned_memory',E);cz,cp=d.get(22,COMMON);hf=hf.read(COMMON,cz);co=Composer(hf,f[0],cp,cc);oq,_,normal=Splan(hf,f[0],cp);return f,hf,E,co,oq,normal,cz,cp
def statsz(Z,r,base):
 return np.outer(Z,Z),(r-base)*Z
def solve(A,B):return np.linalg.solve(A+8.*np.eye(len(B)),B)
def worker(i):
 o=BASE/'factual';lib=Library();atlas=BothAtlas(lib);pol=Policy();gen=Bank();buyer=rd(BASE/'buyer'/'lock.json')['models']['full'];cfg=rd(P.parent/'earned_revisit_v441'/'fit'/'lock.json');rng=np.random.default_rng(4468131+967*i);ct=Counter();seen=set();dim=11;A=np.zeros((dim,dim));B0=np.zeros(dim);theta=np.zeros(dim);records=[];raw=o/f'raw_{i}.jsonl.gz'
 with gzip.open(raw,'xt',encoding='utf8',compresslevel=1) as fp:
  def note(k,v):fp.write(enc([k,v])+'\n')
  for src,boards in fresh.newcases(i,'practice',o,ct):
   root=src['root']
   if root in seen:ct['skipped_repeat']+=1;continue
   seen.add(root);note('case',src);base,cc,ids,side,h,I,bill=initial(src,boards,lib,atlas,cfg,note,ct);due=[];batch=[];thashed=hashlib.sha256(theta.tobytes()).hexdigest()
   for b in (0,1):
    note('branch',b);board=boards[side^b];d=Desk(board,src,lib,base,note,ct);f,hf,E,co,oq,normal,cz,cp=first(d,src,atlas,cc,ids,h,I,pol);r=src['r'];old=oldq(co,r,atlas,ids,normal,cz,pol);p=gen.make(0,E,co,r,atlas,ids,normal,cz,pol,(old,-1,np.zeros(5)));e=gen.make(1,E,co,r,atlas,ids,normal,cz,pol,p);Q=[p[0],e[0]];XX=np.stack([compact(q,inf) for q,_,inf in (p,e)]);eq=same(*Q)
    g,options,bids,learned,x0,x1=greedy(theta,buyer,XX,E,eq,co.valid);g0=greedy(np.zeros(dim),buyer,XX,E,eq,co.valid)[0];pi=np.zeros(3);pi[options]=.3/len(options);pi[g]+=.7;j=int(rng.choice(3,p=pi));note('choice',[options,g0,g,pi,j,thashed,bids,learned])
    if j==0:res,_=d.ordinary('only_chosen',22,hf,f[0],cp,oq);lev=0;sz=[-1,-1]
    else:d.note('paid_proposal',Q[j-1].cert());res,lev,sz=probe(d,'only_chosen',22,hf,f[0],cp,oq,Q[j-1])
    Z=np.r_[(int(j!=0)-sum(pi[1:]))*x0,(int(j==2)-pi[2])*x1];base_a=float((j!=0)*bids[0]+(j==2)*bids[1]);due.append([board,f[0],res,Z,base_a,j,g,g0,pi,sz,lev,thashed,b,co.valid,int(E[0,1]),E])
   for board,inc,res,Z,base_a,j,g,g0,pi,sz,lev,th,b,valid,status,E in due:
    F=res[0];vlist=tuple(sorted(set((inc,F))));Ys=[]
    for t in range(320,336):
     rf,ctrl=board.obs(t,vlist);proof=board.raw(t);assert set(proof['ctrl'])==set(vlist);yI=effect(ctrl[inc]['bit'],rf['bit'],src['g']);yA=effect(ctrl[F]['bit'],rf['bit'],src['g']);Ys.append(yA-yI);note('own_application',[b,t,inc,F,yI,yA,proof]);ct['applications']+=1;ct['control_paths']+=len(vlist);ct['own_application_steps']+=rf['steps']+sum(len(ctrl[v]['sub']) for v in vlist)
    mu=float(np.mean(Ys));H=mu-(res[1]/B)*max(mu,0);batch.append(statsz(Z,H,base_a));re=dict(rt=root,branch=b,t=int(len(seen)-1),valid=valid,status=status,g0=g0,g=g,act=j,pi=pi,bill=res[1],inc=inc,final=F,H=H,mean_observed_gain=mu,base=base_a,Z=Z.tolist(),weight_before=th);records.append(re);note('factual_training_receipt',re);ct['visited']+=1;ct['gate_changed_before_draw']+=int(g!=g0);ct['executed_route_'+str(j)]+=1
   for aa,bb in batch:A+=.5*aa;B0+=.5*bb
   theta=solve(A,B0);note('end',[root,theta])
   if len(seen)%60==0:fp.flush();print('selfpractice',i,len(seen),flush=True)
 p=o/f'stats_{i}.npz';np.savez_compressed(p,A=A,B=B0,theta=theta);rec=o/f'choices_{i}.jsonl.gz'
 with gzip.open(rec,'xt',encoding='utf8') as f:
  for row in records:f.write(enc(row)+'\n')
 return dict(i=i,n=len(seen),ct=ct,raw=dig(raw),choices=dig(rec),stats=dig(p))
def main():
 o=BASE/'factual';o.mkdir();(o/'world').mkdir();wr(o/'start.json',dict(utc=time.time(),sources={p:dig(BASE/p) for p in ('factual446.py','factual_world446.py','FACTUAL.md','buyer/lock.json','generator/lock.json')},seed=fresh.SEED446,windows=fresh.WINDOW446['practice'],starts=fresh.START446))
 with ProcessPoolExecutor(8) as pp:rs=list(pp.map(worker,range(8)))
 AA=np.zeros((11,11));bb=np.zeros(11);rec=[]
 for r in rs:
  with np.load(o/f"stats_{r['i']}.npz") as f:AA+=f['A'];bb+=f['B']
  with gzip.open(o/f"choices_{r['i']}.jsonl.gz",'rb') as f:rec.extend(map(json.loads,f))
 Z=np.stack([x['Z'] for x in rec]);H=np.array([x['H'] for x in rec]);q=np.array([x['base'] for x in rec]);ids=np.array([x['rt'] for x in rec]);arm=np.array([x['act'] for x in rec]);st=np.array([x['status'] for x in rec]);sh=H.copy();moved=0
 for a in range(3):
  for s in (-1,0,1):
   ix=np.flatnonzero((arm==a)&(st==s))
   if len(ix)<2:continue
   ix=ix[np.argsort([hh('fact446:'+str(r)) for r in ids[ix]],kind='stable')];shift=np.unique(ids[ix],return_counts=True)[1].max()
   if 2*shift>len(ix):continue
   j=np.roll(ix,int(shift));assert np.all(ids[ix]!=ids[j]);sh[ix]=H[j];moved+=len(ix)
 assert np.allclose(AA,.5*Z.T@Z) and np.allclose(bb,.5*Z.T@(H-q));counts=sum((Counter(s['ct']) for s in rs),Counter());out=dict(utc=time.time(),roots=len(set(ids)),rows=len(rec),aligned=solve(AA,bb),wrong=solve(AA,.5*Z.T@(sh-q)),moved=moved,ct=counts,shards=rs);wr(o/'lock.json',out);print(enc(dict(roots=out['roots'],ct=counts)),flush=True)
if __name__=='__main__':main()

