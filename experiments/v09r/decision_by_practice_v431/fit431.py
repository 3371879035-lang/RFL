from decision431 import *
def sample(arg):
 name,i=arg;bound=read(P31/'practice'/'bound.json')
 if name=='D':z,X=loadpart(PD/'practice1',P22/'trace_archive',i);f=P31/'practice'/f'D_{i}.npz';assert sha(f)==bound['workers'][i]['sha']
 else:
  z,X=loadpart(P23/'practice1',P23/'trace_new',i);f=P30/'practice'/f'C_{i}.npz';mfest=read(P30/'practice'/'done.json');assert sha(f)==next(r['sha'] for r in mfest['workers'] if r['group']=='C' and r['i']==i)
 dat=dict(np.load(f));assert np.array_equal(dat['ids'],z['id'])
 N,M,C,R,W,eq,rf,mi=models();B=eq[0];agent=Archive(rf);hist=Rehearsal();net=Net();prior=read(P29/'fit'/'model.json');scale=read(P30/'cal'/'fit.json')['scale'];E=embed(B,z['root'],z['px'],z['stats'],z['first'],z['receipt'],z['inc']);ux=np.flatnonzero(z['fund']&(z['inc']==0));rows=[];Xout=[];n=0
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
    if m==3:continue
    if (d,z8) not in prec:
     fr,l=after8(loc,d,z8);zs=np.flatnonzero(l.sum(0)>0);prec[d,z8]=(fr,l,zs.tolist(),net.tables(E[ii],g,q,d,z8,zs)[:,:,j,:])
    fr,l,zs,tb=prec[d,z8];a=result9(fr,l,z9,loc,d,old,mi,prior['beta']);rd=apply_process(a['r9']['full'],loc.u[:,0],a['value'],conditional_logs(tb[zs.index(z9)],m),scale)
    if rd['keep']==a['full']:continue
    xx=context(a,rd,ask,m,q,g,d,e6,e7,old,z8,z9);rows.append([int(z['id'][ii]),int(br['primary']),t,rd['keep']-a['full'],z10,int(y[:8].sum()),int(y[8:].sum())]);Xout.append(xx)
 f=P31/'fit'/f'{name}{i}.npz';np.savez_compressed(f,meta=np.asarray(rows,dtype=np.int64).reshape(-1,7),X=np.asarray(Xout,dtype=float));return dict(group=name,i=i,double=n,orientations=8*n,conflicts=len(rows),sha=sha(f))
def data(tag):
 parts=[np.load(P31/'fit'/f'{tag}{i}.npz') for i in range(8)];return np.concatenate([z['meta'] for z in parts if len(z['meta'])]),np.concatenate([z['X'] for z in parts if len(z['meta'])])
def main():
 o=P31/'fit';o.mkdir();t=time.monotonic()
 with ProcessPoolExecutor(8) as pool:parts=list(pool.map(sample,[(k,i) for k in 'DC' for i in range(8)]))
 md,X=data('D');ic,Xc=data('C');ids,st,_,sg,ex,y1,y2=md.T;y=(y1+y2)/16;G=sg*y;Xe=with_extra(X,ex);fo=fold(ids,4);u0=np.zeros(len(y),int);u1=u0.copy()
 for f in range(4):
  tr=fo!=f;te=~tr
  for out,x in [(u0,X),(u1,Xe)]:out[te]=(sg[te]*pred(fit_head(x[tr],y[tr],ids[tr],st[tr]),x[te]))>0
 gt=(u1-u0)*G;dr={}
 for s in (-1,1):
  mask=sg==s;dr[str(s)]=float(weights(ids[mask],st[mask])@G[mask])
 h=dict(now=fit_head(X,y,ids,st),extra=fit_head(Xe,y,ids,st),ask=fit_head(X,gt,ids,st),direction=dr)
 def report(m,x):
  ids,ss,_,sg,extra,y1,y2=m.T;Y=(y1+y2)/16;G=Y*sg;bc=(sg<0).astype(int);cc=1-bc;tk=[ticket(a,int(b),int(c),h) for a,b,c in zip(x,bc,cc)];now=np.asarray([v['now'] for v in tk]);au=np.asarray([v['table'][k+2] for v,k in zip(tk,extra)]);req=np.array([v['request'] for v in tk]);w=weights(ids,ss)
  return dict(rows=len(x),roots=len(np.unique(ids)),roots_nonzero=len(np.unique(ids[Y!=0])),requests=int(req.sum()),changed_after_retest=int(np.sum(req&(au!=now))),g0_weighted_vs_mask=float(w@((now-bc)*Y)),optional_weighted_vs_mask=float(w@((np.where(req,au,now)-bc)*Y)))
 assert not np.intersect1d(ids,ic[:,0]).size
 h.update(complete=True,parts=parts,archive_D=report(md,X),archive_C=report(ic,Xc),fold_rows_roots=[[int((fo==k).sum()),len(np.unique(ids[fo==k]))] for k in range(4)],oof_nonzero_request_value=int(np.count_nonzero(gt)),seconds=time.monotonic()-t,code={n:sha(P31/n) for n in ['PROTOCOL.md','MODEL.md','binding431.py','decision431.py','fit431.py']},parents={str(f):sha(f) for f in [P31/'practice'/'bound.json',P29/'fit'/'model.json',P30/'fit'/'network.npz',P30/'cal'/'fit.json',P30/'practice'/'done.json']})
 dump(o/'model.json',h);print(h['archive_D'],h['archive_C'],h['oof_nonzero_request_value'],flush=True)
if __name__=='__main__':main()
