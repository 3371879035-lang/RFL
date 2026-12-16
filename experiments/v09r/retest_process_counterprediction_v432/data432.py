from shared432 import *
def prototypes():
 a=read(P30/'practice'/'done.json');ids=[];M=[];parts=[]
 for i in range(8):
  f=P30/'practice'/f'R_{i}.npz';hh=sha(f);assert hh==next(v['sha'] for v in a['workers'] if v['group']=='R' and v['i']==i);parts.append(hh)
  with np.load(f) as z:ids.extend(z['ids'].tolist());M.append(z['M'])
 u,ix=np.unique(ids,return_index=True);m=np.concatenate(M)[ix].transpose(0,2,1,3);x=signature(m).reshape(-1,48);_,_,vt=np.linalg.svd(x-x.mean(0),full_matrices=False);v=vt[0];v*=np.sign(v[np.argmax(np.abs(v))]);proj=x@v;sel=proj>np.median(proj);ce=np.array([x[~sel].mean(0),x[sel].mean(0)])
 for it in range(100):
  cl=np.argmin(((x[:,None]-ce)**2).sum(-1),axis=1);nc=np.stack([x[cl==k].mean(0) for k in range(2)])
  if np.array_equal(ce,nc):break
  ce=nc
 assert len(np.unique(cl))==2
 dump(P32/'data'/'prototypes.json',dict(centres=ce.tolist(),n=len(u),targets=len(x),counts=np.bincount(cl).tolist(),iterations=it+1,inputs=parts,uses_score=False))

def sample(arg):
 name,i=arg;bound=read(P31/'practice'/'bound.json')
 if name=='D':z,X=loadpart(PD/'practice1',P22/'trace_archive',i);f=P31/'practice'/f'D_{i}.npz';assert sha(f)==bound['workers'][i]['sha']
 else:
  z,X=loadpart(P23/'practice1',P23/'trace_new',i);f=P30/'practice'/f'C_{i}.npz';mfest=read(P30/'practice'/'done.json');assert sha(f)==next(r['sha'] for r in mfest['workers'] if r['group']=='C' and r['i']==i)
 dat=dict(np.load(f));assert np.array_equal(dat['ids'],z['id'])
 N,M,C,R,W,eq,rf,mi=models();B=eq[0];agent=Archive(rf);hist=Rehearsal();net=Net();prior=read(P29/'fit'/'model.json');scale=read(P30/'cal'/'fit.json')['scale'];E=embed(B,z['root'],z['px'],z['stats'],z['first'],z['receipt'],z['inc']);ux=np.flatnonzero(z['fund']&(z['inc']==0));rows=[];Xout=[];Mout=[];n=0;ce=np.asarray(read(P32/'data'/'prototypes.json')['centres'])
 for off in range(0,len(ux),48):
  ix=ux[off:off+48];pp=parents(M,C,R,W,B,*[z[nm][ix] for nm in ('root','px','stats','inc','first','receipt')])
  for ii,p in zip(ix,pp):
   o=z['O'][ii];x=X[ii];k4=int(o[0,p['J']]);v=initial424(eq,p,k4,x[0,p['J']],0);q=v['q'];tt=p['s'] if q==0 else 1-p['s'];k5=int(o[1,tt]);br=disposition(v,k5,x[1,tt],B)
   if not (br['primary'] or br['agree']):continue
   k6,k7=map(int,o[2:4,tt])
   if not DU[k6]==DU[k7]==0:continue
   n+=1;c=rf.issue(E[ii],p['j'],k4,q,k5,x[1,tt],br['m']);rr=rf.rules[c['rule']];e6,e7=[int(event(x[h,tt],rr)) for h in (2,3)];old=action(c,k6,e6,k7,e7,mi,int(v['sum_before']+DU[k5]));ph=old['posterior'] if old['winner'] is not None else c['pr'];g=int(dat['goal'][ii]);desc=(E[ii],g,p['j'],q,k4,k5,c)
   loc=agent.local(*desc,ph);card=card429(loc,desc,ph,old,mi,prior,hist,0);sel=card['choose']['adaptive'];askcache={};prec={};y=z['Y'][ii,8:,tt];assert len(y)==16
   for t in range(8):
    b=int(dat['Z'][ii,t,q]%16//4);d=sel[b];idx=q if d==0 else 1-q;z8=int(dat['Z'][ii,t,idx]);z9=int(dat['Z'][ii,(t+1)%8,q]);z10=int(dat['Z'][ii,(t+2)%8,q])//16-2
    if b not in askcache:askcache[b]=choose_read(net,E[ii],g,q,d,b,loc,0)
    ask=askcache[b];j=ask['choice']['j'];m=int(dat['M'][ii,t,idx,j])
    if (d,z8) not in prec:
     fr,l=after8(loc,d,z8);zs=np.flatnonzero(l.sum(0)>0);prec[d,z8]=(fr,l,zs.tolist(),net.tables(E[ii],g,q,d,z8,zs)[:,:,j,:])
    fr,l,zs,tb=prec[d,z8];a=result9(fr,l,z9,loc,d,old,mi,prior['beta']);rd=apply_process(a['r9']['full'],loc.u[:,0],a['value'],conditional_logs(tb[zs.index(z9)],m),scale)
    xx=context(a,rd,ask,m,q,g,d,e6,e7,old,z8,z9);remaining=(np.arange(3,8)+t)%8;hh=int(classify(dat['M'][ii,remaining,q],ce));rows.append([int(z['id'][ii]),int(br['primary']),t,rd['keep']-a['full'],z10,int(y[:8].sum()),int(y[8:].sum()),hh,j]);Xout.append(inputs(E[ii],xx));Mout.append(dat['M'][ii,(t+2)%8,q])
 f=P32/'data'/f'{name}{i}.npz';np.savez_compressed(f,meta=np.asarray(rows,dtype=np.int64),X=np.asarray(Xout,dtype=np.float32),M=np.asarray(Mout,dtype=np.uint8));return dict(group=name,i=i,double=n,orientations=8*n,sha=sha(f))

def parts(tag):
 o=P32/'data';bound=read(o/'bound.json');mt=[];xs=[];ms=[]
 for i in range(8):
  f=o/f'{tag}{i}.npz';assert sha(f)==next(v['sha'] for v in bound['workers'] if (v['group'],v['i'])==(tag,i))
  with np.load(f) as z:mt.append(z['meta']);xs.append(z['X']);ms.append(z['M'])
 return np.concatenate(mt),np.concatenate(xs),np.concatenate(ms)
if __name__=='__main__':
 o=P32/'data';o.mkdir();tm=time.monotonic();prototypes()
 with ProcessPoolExecutor(8) as pool:workers=list(pool.map(sample,[(g,i) for g in 'DC' for i in range(8)]))
 dump(o/'bound.json',dict(complete=True,workers=workers,code=sha(P32/'data432.py'),prototypes=sha(o/'prototypes.json'),parents={str(p):sha(p) for p in [P31/'practice'/'bound.json',P30/'practice'/'done.json',P29/'fit'/'model.json',P30/'cal'/'fit.json']},seconds=time.monotonic()-tm));print(workers)
