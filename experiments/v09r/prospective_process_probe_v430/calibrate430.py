from reader430 import *
def sample(i):
 z,X=loadpart(P23/'practice1',P23/'trace_new',i);f=P30/'practice'/f'C_{i}.npz';mfest=read(P30/'practice'/'done.json');assert sha(f)==next(r['sha'] for r in mfest['workers'] if r['group']=='C' and r['i']==i);dat=dict(np.load(f));assert np.array_equal(dat['ids'],z['id'])
 N,M,C,R,W,eq,rf,mi=models();B=eq[0];agent=Archive(rf);hist=Rehearsal();net=Net();prior=read(P29/'fit'/'model.json');E=embed(B,z['root'],z['px'],z['stats'],z['first'],z['receipt'],z['inc']);ux=np.flatnonzero(z['fund']&(z['inc']==0));rows=[]
 for off in range(0,len(ux),48):
  ix=ux[off:off+48];pp=parents(M,C,R,W,B,*[z[n][ix] for n in ('root','px','stats','inc','first','receipt')])
  for ii,p in zip(ix,pp):
   o=z['O'][ii];x=X[ii];k4=int(o[0,p['J']]);v=initial424(eq,p,k4,x[0,p['J']],0);q=v['q'];tt=p['s'] if q==0 else 1-p['s'];k5=int(o[1,tt]);br=disposition(v,k5,x[1,tt],B)
   if not (br['primary'] or br['agree']):continue
   k6,k7=map(int,o[2:4,tt])
   if not DU[k6]==DU[k7]==0:continue
   c=rf.issue(E[ii],p['j'],k4,q,k5,x[1,tt],br['m']);rr=rf.rules[c['rule']];old=action(c,k6,int(event(x[2,tt],rr)),k7,int(event(x[3,tt],rr)),mi,int(v['sum_before']+DU[k5]));ph=old['posterior'] if old['winner'] is not None else c['pr'];g=int(dat['goal'][ii]);desc=(E[ii],g,p['j'],q,k4,k5,c)
   loc=agent.local(*desc,ph);card=card429(loc,desc,ph,old,mi,prior,hist,0);sel=card['choose']['adaptive'];K=int(dat['K'][ii,q]);assert K==klabel(z['Y'][ii,8:,tt].mean());cached={}
   for t in (0,2,4,6):
    b=int(dat['Z'][ii,t,q]%16//4);d=sel[b];idx=q if d==0 else 1-q;z8=int(dat['Z'][ii,t,idx]);z9=int(dat['Z'][ii,t+1,q])
    if b not in cached:cached[b]=choose_read(net,E[ii],g,q,d,b,loc,0)
    ask=cached[b];j=ask['choice']['j'];m=int(dat['M'][ii,t,idx,j]);first,L=after8(loc,d,z8);post=normalize(np.asarray(first['full'])*L[:,z9]);conditional=net.tables(E[ii],g,q,d,z8,z9)[0,:,j];ell=conditional_logs(conditional,m);rows.append([int(z['id'][ii]),int(br['primary']),K,j,m,*post,*ell])
 a=P30/'cal'/f'part_{i}.npz';np.savez_compressed(a,rows=np.array(rows,dtype=float));return dict(i=i,n=len(rows),sha=sha(a))
def weights(ids,st):
 v=np.zeros(len(st))
 for s in (0,1):
  mask=st==s;_,n,count=np.unique(ids[mask],return_inverse=True,return_counts=True);w=1/count[n];v[mask]=.5*w/w.sum()
 return v
def posterior(base,L,temp):
 v=np.log(base)+temp*L;w=np.exp(v-v.max(1,keepdims=True));return w/w.sum(1,keepdims=True)
def main():
 o=P30/'cal';o.mkdir();nn=read(P30/'fit'/'network.json');assert nn['complete'] and nn['sha']==sha(P30/'fit'/'network.npz');timer=time.monotonic()
 with ProcessPoolExecutor(8) as ex:parts=list(ex.map(sample,range(8)))
 v=np.concatenate([np.load(o/f'part_{i}.npz')['rows'] for i in range(8)]);ids,st,k,j,m=v[:,:5].T.astype(np.int64);base=v[:,5:8];L=v[:,8:];mask=fold(ids,2)==0;w=weights(ids[mask],st[mask]);truth=L[mask][np.arange(mask.sum()),k[mask]]
 def grad(temp):return float(w@((posterior(base[mask],L[mask],temp)*L[mask]).sum(1)-truth)+.02*temp)
 if grad(0)>=0:temp=0.
 else:
  lo=0.;hi=1.
  while grad(hi)<0:hi*=2
  for _ in range(50):
   mid=(hi+lo)/2
   if grad(mid)<0:lo=mid
   else:hi=mid
  temp=(lo+hi)/2
 tbl={}
 for tag,bb in [('fit',mask),('development',~mask)]:
  w1=weights(ids[bb],st[bb]);zz=np.where(bb)[0];tbl[tag]=dict(roots=len(np.unique(ids[bb])),primary_roots=len(np.unique(ids[bb&(st==1)])),pairs=len(zz),readable=float(w1@(m[bb]!=3)),weighted_nll={n:float(w1@(-np.log(posterior(base[bb],L[bb],t)[np.arange(len(zz)),k[bb]]))) for n,t in [('masked',0),('learnt',temp),('raw',1)]})
 assert not np.intersect1d(ids[mask],ids[~mask]).size
 par=[P29/'fit'/'model.json',P30/'fit'/'network.npz',P30/'fit'/'network.json',P30/'practice'/'done.json'];code=['PROTOCOL.md','MODEL.md','feature430.py','source430.py','train430.py','net430.py','reader430.py','calibrate430.py'];dump(o/'fit.json',dict(complete=True,scale=temp,grad_at_zero=grad(0),tables=tbl,seconds=time.monotonic()-timer,parents={str(p):sha(p) for p in par},code={n:sha(P30/n) for n in code},parts=parts));print(temp,tbl)
if __name__=='__main__':main()
