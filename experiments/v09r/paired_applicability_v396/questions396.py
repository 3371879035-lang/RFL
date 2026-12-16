from learner396 import *
RLS=('condition','matched','old_query','ordinary')
def possible(root,g,nom,available):
 I,J=np.triu_indices(len(root),1);take=available[I]&available[J]&(g[I]==g[J])&(nom[I]==nom[J]);I,J=I[take],J[take];ix=np.repeat(np.arange(len(I)),4);aa=np.tile(np.arange(4),len(I));sel=aa!=nom[I[ix]];return I[ix[sel]],J[ix[sel]],aa[sel]
def expected(Cand,ix,jx,ac,wit):
 d=Cand['v'];p=Cand['p'];w=Cand['w'];nom=Cand['nom'];res=np.zeros(len(ix));v0=np.einsum('nam,am->na',d,w)
 for a in np.unique(ac):
  pos=np.flatnonzero(ac==a);view=wit[nom[wit]!=a]
  if not len(view):continue
  other=v0[view].copy();other[:,a]=-np.inf;bb=other.max(1);gains=d[view,a]-bb[:,None];before=np.maximum(0,gains@w[a]).mean()
  for nn in range(0,len(pos),120):
   ss=pos[nn:nn+120];one=p[ix[ss],a].transpose(0,2,1);two=p[jx[ss],a].transpose(0,2,1);L=(one[:,:,None,:]*two[:,None,:,:]*w[a]).reshape(len(ss),81,M);after=np.maximum(0,L@gains.T).sum(1).mean(1);res[ss]=after-before
 return res
def select(g,nom,roots,Q,fail,ctx,oldgap,lottery,n_budget):
 rng=np.random.default_rng(lottery);live=np.flatnonzero(nom>=0);perm=rng.permutation(live);nw=min(10,max(1,len(live)//7));wit=perm[:nw];available=nom>=0;available[wit]=False;I,J,A=possible(roots,g,nom,available);capacity=sum(np.sum(available&(nom==n)&(g==gg))//2 for n in range(4) for gg in (1,2));N=min(n_budget,int(capacity));mask=np.zeros(len(roots),bool);rs={};delta=ctx[:,None,:]-ctx[None,:,:];distmat=np.mean(delta*delta,2);dist=distmat[I,J];mods=Q['condition'];grp=(g[I]*4+nom[I])*4+A
 if not N:return {role:[] for role in RLS},wit
 score=expected(dict(mods,nom=nom),I,J,A,wit);same=mods['side'][I,A]==mods['side'][J,A]
 # Form a local neighbourhood before looking at the predicted value of a trial; unlike choosing the most divergent points anywhere.
 def near(ix):
  ends=np.r_[I[ix],J[ix]];dd=np.r_[dist[ix],dist[ix]];den=np.full(len(roots),np.inf)
  for h in np.unique(ends):
   ds=dd[ends==h];den[h]=np.partition(ds,min(5,len(ds)-1))[min(5,len(ds)-1)]
  return ix[(dist[ix]<=den[I[ix]])|(dist[ix]<=den[J[ix]])]
 def pair_take(ii,role,kind,m,prior=False):
  i,j,a=int(I[ii]),int(J[ii]),int(A[ii]);o=Q[role];w=o['w'][a];rr=float(score[ii]) if role=='condition' else None;h0,h1=(i,j) if (fail[role][i] or not fail[role][j]) else (j,i)
  return dict(h=[h0,h1],roots=[int(roots[h0]),int(roots[h1])],a=a,natural=int(nom[i]),goal=int(g[i]),why=kind,source_failed=bool(fail[role][h0]),same_side=bool(o['side'][i,a]==o['side'][j,a]),distance=float(dist[ii]),information=rr,weights=w.tolist(),side=o['side'][[h0,h1],a].tolist(),gains=o['v'][[h0,h1],a].tolist(),facts=o['p'][[h0,h1],a].tolist())
 def candidate(ix,role,kind,unused,yrng,target=None):
  ok=unused[I[ix]]&unused[J[ix]]
  if target is not None:ok&=(A[ix]==target['a'])&(g[I[ix]]==target['goal'])&(nom[I[ix]]==target['natural'])
  pool=ix[ok];pf=pool[fail[role][I[pool]]|fail[role][J[pool]]];ordinary=(kind=='schedule' or role=='ordinary')
  if not ordinary and len(pf):pool=pf
  elif not ordinary:kind='no_failure_fill'
  # Near calculated per action, not by counting the same root pair several times under three commands.
  vv=[]
  for ac in np.unique(A[pool]):
   s=pool[A[pool]==ac]
   if role=='condition' and kind=='directed':
    cross=s[~same[s]];s=cross if len(cross) else s
   vv.extend(near(s).tolist())
  s=np.array(vv,int);assert len(s)
  t=s[yrng.permutation(len(s))]
  if ordinary or role=='matched':ii=t[0]
  elif role=='condition':ii=t[int(np.argmax(score[t]))]
  else:
   dif=np.maximum(np.where(fail[role][I[t]],oldgap[I[t],A[t]],0),np.where(fail[role][J[t]],oldgap[J[t],A[t]],0));ii=t[int(np.argmax(dif))]
  unused[I[ii]]=unused[J[ii]]=False;return int(ii),kind
 ix=np.arange(len(I));start=[];available0=available.copy()
 for _ in range((N+3)//4): # shared ordinary practice
  ii,mode=candidate(ix,'ordinary','schedule',available0,rng);start.append(ii)
 for ri,role in enumerate(RLS):
  rr=np.random.default_rng(lottery+17+ri*801);unused=available0.copy();plan=[pair_take(ii,role,'schedule',False) for ii in start]
  for p in range(len(plan),N):
   goal=rs['condition'][p] if role=='matched' else None;t,kind=candidate(ix,role,'directed' if role!='ordinary' else 'ordinary',unused,rr,goal);plan.append(pair_take(t,role,kind,False))
  rs[role]=plan
 return rs,wit

