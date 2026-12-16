from selector429 import *

def sample(i):
 z,X=loadpart(P23/'practice1',P23/'trace_new',i);Cdat=dict(np.load(P27/'fit'/f'cal_{i}.npz'));assert np.array_equal(Cdat['ids'],z['id'])
 N,M,C,R,W,eq,rf,mi=models();B=eq[0];agent=Archive(rf);rh=Rehearsal();beta=read(P28/'fit'/'model.json')['beta'];E=embed(B,z['root'],z['px'],z['stats'],z['first'],z['receipt'],z['inc']);ux=np.flatnonzero(z['fund']&(z['inc']==0));rows=[];checks=0
 for off in range(0,len(ux),48):
  ix=ux[off:off+48];pp=parents(M,C,R,W,B,*[z[n][ix] for n in ('root','px','stats','inc','first','receipt')])
  for ii,p in zip(ix,pp):
   o=z['O'][ii];x=X[ii];k4=int(o[0,p['J']]);v=initial424(eq,p,k4,x[0,p['J']],0);q=v['q'];tt=p['s'] if q==0 else 1-p['s'];k5=int(o[1,tt]);br=disposition(v,k5,x[1,tt],B)
   if not (br['primary'] or br['agree']):continue
   k6,k7=map(int,o[2:4,tt])
   if not DU[k6]==DU[k7]==0:continue
   c=rf.issue(E[ii],p['j'],k4,q,k5,x[1,tt],br['m']);rr=rf.rules[c['rule']];old=action(c,k6,int(event(x[2,tt],rr)),k7,int(event(x[3,tt],rr)),mi,int(v['sum_before']+DU[k5]));ph=old['posterior'] if old['winner'] is not None else c['pr'];desc=(E[ii],int(Cdat['goal'][ii]),p['j'],q,k4,k5,c)
   loc=agent.local(*desc,ph);A,k0=decisions(loc,old,mi,beta);op=rh.predict(desc,ph,A,k0);raw=np.array(op['raw'])[:,:,0]
   obs=Cdat['Z'][ii,:8].astype(int);tar,alt,z9=obs[PAIR_I,q],obs[PAIR_I,1-q],obs[PAIR_J,q];b8=tar%16//4;assert np.array_equal(b8,alt%16//4);a0=k0[z9];val=float(z['Y'][ii,8:,tt].mean())
   U=np.column_stack([A[d,s8,z9]-a0 for d,s8 in enumerate((tar,alt))])*val
   for d,s8 in enumerate((tar,alt)):
    x8=int(s8[0]);x9=int(z9[0]);a,L=after8(loc,d,x8);assert A[d,x8,x9]==result9(a,L,x9,loc,d,old,mi,beta)['full'] and k0[x9]==confirm_only(loc,old,mi,beta,x9)['keep'];checks+=1
   for b in np.unique(b8):
    m=b8==b;rows.append([int(z['id'][ii]),int(br['primary']),int(b),int(m.sum()),*raw[b],*U[m].mean(0)])
 f=P29/'fit'/f'case_{i}.npz';np.savez_compressed(f,rows=np.array(rows,dtype=float));return dict(i=i,rows=len(rows),checks=checks,sha=sha(f))
def weights(x):
 w=np.zeros(len(x))
 for s in (0,1):
  ok=x[:,1]==s;_,inv=np.unique(x[ok,0],return_inverse=True);n=x[ok,3];v=n/np.bincount(inv,weights=n)[inv];w[ok]=.5*v/v.sum()
 return w
def finish(rs):
 f=P29/'fit';v=np.concatenate([np.load(f/f'case_{i}.npz')['rows'] for i in range(8)]);ids=v[:,0].astype('int64');sp=fold(ids,2);fit=sp==0;w=weights(v[fit]);x=v[:,4:6];y=v[:,6:8];mu=w@x[fit];sig=np.maximum(1e-12,np.sqrt(w@((x[fit]-mu)**2)));Z=(x-mu)/sig;err=y[fit]-x[fit];bias=w@err;corr=np.linalg.solve(Z[fit].T@(w[:,None]*Z[fit])+.1*np.eye(2),Z[fit].T@(w[:,None]*(err-bias)))
 cal=dict(mean=mu.tolist(),scale=sig.tolist(),bias=bias.tolist(),correction=corr.tolist(),ridge=.1);g=x+bias+Z@corr;tables={}
 for n,m in [('fit',fit),('development_only',~fit)]:
  ww=weights(v[m]);sel=(g[m,1]>g[m,0]).astype(int);ii=np.flatnonzero(m);tables[n]=dict(roots=len(np.unique(ids[m])),primary_roots=len(np.unique(ids[m&(v[:,1]==1)])),rows=len(ii),raw=(ww@x[m]).tolist(),calibrated=(ww@g[m]).tolist(),realized=(ww@y[m]).tolist(),raw_mse=(ww@(x[m]-y[m])**2).tolist(),calibrated_mse=(ww@(g[m]-y[m])**2).tolist(),selected_contrast=float(ww@sel),observed_selected_gain=float(ww@y[ii,sel]))
 old=read(P28/'fit'/'model.json');par=[P28/'fit'/'model.json',P29/'practice'/'bank.json',P27/'fit'/'archives.json'];m=dict(complete=True,opportunity=cal,info428=old['selector'],beta=old['beta'],practice=tables,intersection=int(np.intersect1d(ids[fit],ids[~fit]).size),parents={str(p):sha(p) for p in par},code={n:sha(P29/n) for n in ('selector429.py','fit429.py','MODEL.md','PROTOCOL.md')},parts=rs);assert not m['intersection'];dump(f/'model.json',m);print(tables,flush=True)
if __name__=='__main__':
 (P29/'fit').mkdir();b=read(P29/'practice'/'bank.json');assert not b['intersections'] and sha(P29/'practice'/'rehearsal.npz')==b['sha']
 with ProcessPoolExecutor(8) as ex:rows=list(ex.map(sample,range(8)))
 finish(rows)
