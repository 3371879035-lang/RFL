from baseb import *
def worker(i):
 M=Actor(H/'fit1'/'response_profiles.npz');stats={};ct=Counter()
 for tag in ('old','new'):
  G=R=None
  for f in sorted((H/('data_'+tag)).glob('*_'+str(i)+'.npz')):
   with np.load(f) as d:ctx,X,Q,N,S,Y=(d[k] for k in ('ctx','X','Q','N','S','Y'))
   for ci,xx,(q,qo),m,obs,tar in zip(ctx,X,Q,N,S,Y):
    x=xx[:m];q=int(q);qo=int(qo);uq=int(DU[qo]);pi,law=M.law(ci,x);w=observe(pi,law,q,qo);z=plan(law,w,q,uq);a=z['a'];b0=int(z['fixed'][a]);val=np.r_[(tar[:m]@DU)/4,0.]
    for t in range(2):
     o=int(obs[t,a]);du=DU[obs[1-t,:m]];lock=historical_keep(q,uq,a,int(DU[o]),du);v=val[lock];F,vg=feats(x,law,w,z,a,q,uq,o);D=F-F[b0];err=(v-v[b0])-(vg-vg[b0]);wt=.5/m
     if G is None:G=np.zeros((D.shape[1],D.shape[1]));R=np.zeros(D.shape[1])
     G+=wt*(D.T@D);R+=wt*(D.T@err)
    ct[tag]+=1
  stats[tag+'G']=G;stats[tag+'R']=R
 np.savez_compressed(P/'fit1'/f'{i}.npz',**stats);return i,dict(ct)
if __name__=='__main__':
 out=P/'fit1';out.mkdir();st=time.monotonic();dump(out/'start.json',dict(base=sha(H/'fit1'/'response_profiles.npz'),old=sha(H/'data_old'/'exit.json'),new=sha(H/'data_new'/'exit.json'),files={k:sha(P/k) for k in ('PROTOCOL.md','baseb.py','fitb.py')}))
 with ProcessPoolExecutor(8) as ex:rows=list(ex.map(worker,range(8)))
 sums={};cc=Counter()
 for i,c in rows:
  cc.update(c)
  with np.load(out/f'{i}.npz') as d:
   for n in d.files:sums[n]=sums.get(n,0)+d[n]
 alpha=cc['new']/cc['old'];mat=sums['newG']+alpha*sums['oldG'];rhs=sums['newR']+alpha*sums['oldR'];weight=np.linalg.solve(mat+8*np.eye(len(mat)),rhs)
 np.save(out/'credit.npy',weight,allow_pickle=False);dump(out/'exit.json',dict(complete=True,seconds=time.monotonic()-st,roots=cc,coefficients=len(weight),ridge=8.,sha=sha(out/'credit.npy')));print(cc,len(weight))

