from bridge427 import *
def learn(i):
 z,X=loadpart(P23/'practice1',P23/'trace_new',i);a=dict(np.load(P27/'fit'/f'cal_{i}.npz'));assert np.array_equal(z['id'],a['ids'])
 N,M,C,R,W,eq,rf,mi=models();B=eq[0];bridge=Bridge(rf);E=embed(B,z['root'],z['px'],z['stats'],z['first'],z['receipt'],z['inc'])
 ix=np.flatnonzero(z['fund']&(z['inc']==0));study=[]
 for lo in range(0,len(ix),48):
  ids=ix[lo:lo+48];pp=parents(M,C,R,W,B,*[z[n][ids] for n in ('root','px','stats','inc','first','receipt')])
  for ii,p in zip(ids,pp):
   O=z['O'][ii];x=X[ii];k4=int(O[0,p['J']]);v=initial424(eq,p,k4,x[0,p['J']],0);q=v['q'];tt=p['s'] if q==0 else 1-p['s'];k5=int(O[1,tt]);bb=disposition(v,k5,x[1,tt],B)
   if not (bb['primary'] or bb['agree']):continue
   c=rf.issue(E[ii],p['j'],k4,q,k5,x[1,tt],bb['m']);r=rf.rules[c['rule']];g=int(a['goal'][ii]);bd=bridge.issue(E[ii],g,p['j'],q,k4,k5,c);ss=int(v['sum_before']+DU[k5]);y=float(z['Y'][ii,8:,tt].mean());num=den=err=nc=ng=0
   for t in (2,4,6):
    s1=int(O[t,tt]);s2=int(O[t+1,tt])
    if DU[s1]!=0 or DU[s2]!=0:continue
    old=action(c,s1,int(event(x[t,tt],r)),s2,int(event(x[t+1,tt],r)),mi,ss)
    for zz in a['Z'][ii,:8,q]:
     rr=decide(c,bd,old,s1,s2,int(zz),mi,1.);m=rr['value']['old_process'];d=rr['bridge']['delta'];num+=d*(y-m);den+=d*d;err+=(y-m)**2;nc+=1;ng+=int(rr['bridge']['winner'] is not None)
   if nc:study.append([int(z['id'][ii]),int(bb['primary']),nc,ng,num,den,err])
 return study
if __name__=='__main__':
 f=P27/'fit';m=read(f/'archives.json');assert all(sha(f/(r['archive']+'_'+str(r['i'])+'.npz'))==r['sha'] for r in m['workers']);tm=time.monotonic()
 with ProcessPoolExecutor(8) as pool:rows=[a for s in pool.map(learn,range(8)) for a in s]
 ids,st,n,ng,num,den,err=np.array(rows).T;w=np.zeros(len(n))
 for ss in (0,1):
  ok=st==ss;_,j,ct=np.unique(ids[ok],return_inverse=True,return_counts=True);v=1/ct[j];w[ok]=.5*v/v.sum()/n[ok]
 nn=w@num;dd=w@den;alpha=float(np.clip(nn/dd,0,1)) if dd else 0.;o=dict(complete=True,alpha=alpha,unclipped=float(nn/dd) if dd else None,cal_roots=len(np.unique(ids)),cal_rows=len(n),cal_pair_readings=int(n.sum()),cal_accepted=int(ng.sum()),raw_num=float(nn),raw_den=float(dd),calibration_direct_mse=float(w@err),calibration_new_mse=float(w@err-2*alpha*nn+alpha*alpha*dd),sources={n:sha(P27/n) for n in ('archive427.py','bridge427.py','fit427.py','PROTOCOL.md')},archive_sha=sha(f/'archives.json'),wall=time.monotonic()-tm)
 dump(f/'model.json',o);print(o,flush=True)
