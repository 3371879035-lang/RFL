from model428 import *
def sample(i):
 z,X=loadpart(P23/'practice1',P23/'trace_new',i);Cdat=dict(np.load(P27/'fit'/f'cal_{i}.npz'));assert np.array_equal(Cdat['ids'],z['id'])
 N,M,C,R,W,eq,rf,mi=models();B=eq[0];agent=Archive(rf);E=embed(B,z['root'],z['px'],z['stats'],z['first'],z['receipt'],z['inc']);ux=np.flatnonzero(z['fund']&(z['inc']==0));rows=[]
 for off in range(0,len(ux),48):
  ix=ux[off:off+48];pp=parents(M,C,R,W,B,*[z[n][ix] for n in ('root','px','stats','inc','first','receipt')])
  for i0,p in zip(ix,pp):
   o=z['O'][i0];x=X[i0];k4=int(o[0,p['J']]);v=initial424(eq,p,k4,x[0,p['J']],0);q=v['q'];tt=p['s'] if q==0 else 1-p['s'];k5=int(o[1,tt]);b=disposition(v,k5,x[1,tt],B)
   if not (b['primary'] or b['agree']):continue
   k6,k7=map(int,o[2:4,tt])
   if not DU[k6]==DU[k7]==0:continue
   cc=rf.issue(E[i0],p['j'],k4,q,k5,x[1,tt],b['m']);rr=rf.rules[cc['rule']];old=action(cc,k6,int(event(x[2,tt],rr)),k7,int(event(x[3,tt],rr)),mi,int(v['sum_before']+DU[k5]));ph=old['posterior'] if old['winner'] is not None else cc['pr']
   loc=agent.local(E[i0],int(Cdat['goal'][i0]),p['j'],q,k4,k5,cc,ph);val=float(z['Y'][i0,8:,tt].mean());ktrue=int(klabel(val))
   for t in (0,2,4,6):
    xs=[];sc=[];dd=[];mm=[]
    for opt in (0,1):
     code=int(Cdat['Z'][i0,t,q if opt==0 else 1-q]);z9=int(Cdat['Z'][i0,t+1,q]);a,l9=after8(loc,opt,code);r=result9(a,l9,z9,loc,opt,old,mi,1.)
     sc.append(40*np.log(a['full'][ktrue]/a['score_base'][ktrue])/loc.cost[opt]);dd.append(r['shift']);mm.append(r['direct']);xs.append(code%16//4)
    assert xs[0]==xs[1];rows.append([int(z['id'][i0]),int(b['primary']),*loc.features[xs[0],1:],*sc,*dd,*mm,val])
 f=P28/'fit'/f'case_{i}.npz';np.savez_compressed(f,rows=np.array(rows,dtype=float));return dict(source=i,rows=len(rows),sha=sha(f))
def wgt(ids,st):
 w=np.zeros(len(st))
 for s in (0,1):
  ok=st==s;_,ix,c=np.unique(ids[ok],return_inverse=True,return_counts=True);z=1/c[ix];w[ok]=.5*z/z.sum()
 return w
def finish(rs):
 f=P28/'fit';rows=np.concatenate([np.load(f/f'case_{i}.npz')['rows'] for i in range(8)]);ids=rows[:,0].astype(np.int64);st=rows[:,1];x=rows[:,2:4];sc=rows[:,4:6];delta=rows[:,6:8];direct=rows[:,8:10];y=rows[:,10];sp=fold(ids,2);a=sp==0;c=~a
 w=wgt(ids[a],st[a]);mu=w@x[a];sig=np.sqrt(w@((x[a]-mu)**2));sig=np.maximum(sig,1e-12);Z=(x-mu)/sig;obs=sc[:,0]-sc[:,1];bias=float(w@obs[a]);wf=np.linalg.solve(Z[a].T@(w[:,None]*Z[a])+.05*np.eye(2),Z[a].T@(w*(obs[a]-bias)))
 sel=dict(mean=mu.tolist(),scale=sig.tolist(),weights=wf.tolist(),bias=bias,ridge=.05);choice=(Z@wf+bias<0).astype(int);w2=wgt(ids[c],st[c]);D=delta[c];err=y[c,None]-direct[c];num=w2@(D*err).mean(1);den=w2@(D*D).mean(1);raw=float(num/den) if den else 0.;beta=float(np.clip(raw,0,1))
 tables={}
 for tag,mask in [('fit_selector',a),('held_selector_fit_scale',c)]:
  w=wgt(ids[mask],st[mask]);ii=np.where(mask)[0];cs=choice[mask];tables[tag]=dict(roots=len(np.unique(ids[mask])),rows=len(ii),primary_roots=len(np.unique(ids[mask&(st==1)])),weighted_fraction_contrast=float(w@cs),gain_per_40={n:float(w@v) for n,v in [('adaptive',sc[ii,cs]),('fixed_target',sc[ii,0]),('fixed_contrast',sc[ii,1]),('uncalibrated',sc[ii,(x[ii,1]>x[ii,0]).astype(int)])]})
 m=dict(complete=True,selector=sel,beta=beta,raw_beta=raw,num=float(num),den=float(den),C2_direct_mse=float(w2@np.mean(err*err,1)),C2_new_mse=float(w2@np.mean((err-beta*D)**2,1)),practice=tables,roots_overlap=int(np.intersect1d(ids[a],ids[c]).size),archive_roots=9258,parents={str(P27/'fit'/'archives.json'):sha(P27/'fit'/'archives.json'),str(P26/'fit'/'model.json'):sha(P26/'fit'/'model.json')},code={n:sha(P28/n) for n in ('model428.py','fit428.py','PROTOCOL.md','MODEL.md')},parts=rs)
 assert m['roots_overlap']==0;dump(f/'model.json',m);print(dict(beta=beta,select=sel,practice=tables),flush=True)
if __name__=='__main__':
 oo=P28/'fit';oo.mkdir();old=read(P27/'fit'/'archives.json');assert old['complete'] and all(sha(P27/'fit'/(v['archive']+'_'+str(v['i'])+'.npz'))==v['sha'] for v in old['workers'])
 with ProcessPoolExecutor(8) as ex: rs=list(ex.map(sample,range(8)))
 finish(rs)
