from fit445 import readphase
from policy445 import *
def main():
 names=('rt','y','inc','ch','mem','first','firstO','cp','valid','field','levels','sz','sw','on','question','hL','hJ','vt','info','change','rules')
 d=readphase('blind',names);rt=d['rt'];rr,iv,ns=np.unique(rt,return_inverse=True,return_counts=True);n=len(rt);M=len(rr);idx=np.random.default_rng(4458301).integers(M,size=(3000,M));a=np.arange(n)[:,None];b=np.arange(2)[None,:];I=d['inc'][:,None];yv=d['y'];y=yv.mean(2);halves=[yv[:,:,k::2].mean(2) for k in (0,1)];Z=d['field'];st=d['mem'][...,0];va=d['valid'];q=d['question'];vts=d['vt'];lev=d['levels'];Y=lambda u,m=y:m[a,b,u]
 def bundle(x):
  cs=np.bincount(iv,weights=x.mean(1)/ns[iv],minlength=M);return [float(cs.mean()),*np.quantile(cs[idx].mean(1),[.025,.975]).tolist()]
 def arr(name):
  j=ARMS.index(name);z=Z[...,j,:];one=d['firstO'] if name=='ordinary_twice' else d['first'];return z,one
 def meas(name):
  z,f=arr(name);v=Y(z[...,0]);old=Y(f[...,0]);base=Y(I);g=v-old;g1=old-base;c=z[...,1];c1=f[...,1];a2=old+(1-c/B)*g;a1=base+(1-c1/B)*g1;ht=old+(1-c/B)*np.maximum(g,0)+np.minimum(g,0)
  return dict(F=v,C=c,area=a2,H=ht,twoarea=(a1+a2)/2,twoc=c1+c,total_cost=d['ch'][:,None]+c1+c,carry=old,delta=g)
 def comp(x,y0):
  X=meas(x);O=meas(y0);p,o=arr(x)[0],arr(y0)[0];dx=X['F']-O['F'];met={k:bundle((X[k]-O[k])*(1. if k in ('C','twoc','total_cost') else 1000.)) for k in X};stable=[Y(p[...,0],h)-Y(o[...,0],h) for h in halves]
  return dict(m=met,final_diff=int((p[...,0]!=o[...,0]).sum()),nom_diff=int((p[...,2]!=o[...,2]).sum()),better_equal_worse=[int(v.sum()) for v in (dx>0,dx==0,dx<0)],both_better_worse=[int(((stable[0]>0)&(stable[1]>0)).sum()),int(((stable[0]<0)&(stable[1]<0)).sum())])
 pairs=[('reform',k) for k in ('old_question','shared_practice','ordinary_twice','pool','mislinked','quarter')]+[('force_reform',k) for k in ('force_old','force_mask','shared_practice')]+[('old_question','shared_practice'),('pool','shared_practice'),('mislinked','shared_practice'),('shared_practice','ordinary_twice')]
 stats={k:{'levels':np.bincount(lev[...,j].ravel(),minlength=3),'mean_steps':bundle(meas(k)['C']),'absolute_future':bundle(meas(k)['F']),'mean_twoc':bundle(meas(k)['twoc'])} for j,k in enumerate(ARMS)}
 plan_counts={}
 for ii,nm in enumerate(('reform','old_question','pool','mislinked','quarter')):
  difplan=np.zeros(st.shape,bool)
  for i in range(n):
   for h in (0,1):difplan[i,h]=(descriptor(q[i,h,ii,0],d['rules'][i])!=descriptor(q[i,h,1,0],d['rules'][i]))
  jj=ARMS.index(nm);diffab=np.any(np.sort(q[...,ii,1:],axis=-1)!=np.sort(q[...,1,1:],axis=-1),axis=-1);dist=np.abs(d['hJ'][...,ii,0,:]-d['hJ'][...,ii,1,:]).sum(-1)/2
  plan_counts[nm]=dict(chosen=int(d['change'][...,ii].sum()),different_physical=int(difplan.sum()),different_pair=int(diffab.sum()),different_signed_nomination_table=int(np.any(vts[...,ii,:]!=vts[...,1,:],axis=-1).sum()),spread_gt_point1=int((va&(dist>.1)).sum()),different_interpretation_cells=int((va&(np.ptp(vts[...,ii,2:],axis=-1)>0)).sum()),states=[dict(state=k,total=int((st==k).sum()),eligible=int(((st==k)&va).sum()),changed=int(((st==k)&d['change'][...,ii]).sum()),physical=int(((st==k)&difplan).sum()),paid=int(((st==k)&(lev[...,jj]>0)).sum())) for k in range(3)])
 OO=arr('shared_practice')[0];good=np.ones((*st.shape,4),bool)
 for h in halves:good&=h[:,:,None,:].squeeze(2)>Y(OO[...,0],h)[...,None]
 goodat=lambda ids:np.take_along_axis(good,ids[...,None],axis=-1)[...,0]
 any4=good.any(-1);opps={}
 for pi,nm,forced in ((0,'reform','force_reform'),(1,'old_question','force_old')):
  r=arr(nm)[0];fo=arr(forced)[0];opp=(np.take_along_axis(good,vts[...,pi,:],axis=-1)).any(-1);picked=(lev[...,ARMS.index(nm)]>0);cond=any4&va
  opps[nm]=dict(available=int(any4.sum()),eligible=int(cond.sum()),can_nominate_better_on_any_signed_reading=int((cond&opp).sum()),real_forced_nom=int((cond&goodat(fo[...,2])).sum()),real_forced_kept=int((cond&goodat(fo[...,0])).sum()),opened_when_available=int((cond&picked).sum()),real_main_nom=int((cond&picked&goodat(r[...,2])).sum()),real_main_kept=int((cond&picked&goodat(r[...,0])).sum()))
 pred={}
 for pi,nm,forced in ((0,'reform','force_reform'),(1,'old_question','force_old')):
  j=ARMS.index(forced);fs=lev[...,j]==2;ans=d['sz'][...,j,:];actions=q[...,pi,1:];deltas=[Y(actions[...,0],h)-Y(actions[...,1],h) for h in halves];pos=(deltas[0]>0)&(deltas[1]>0);neg=(deltas[0]<0)&(deltas[1]<0);sel=fs&(pos|neg);h0=d['hJ'][...,pi,:,:];pr=np.where(pos[...,None],h0[...,0,:],h0[...,1,:]);av=h0.mean(-2);z=np.maximum(0,2*ans[...,0]+ans[...,1]);tar=np.eye(4)[z];loss=((pr-tar)**2).sum(-1);bl=((av-tar)**2).sum(-1)
  pred[nm]=dict(both_halves_direction_and_forced=int(sel.sum()),predicted_brier=float(loss[sel].mean()) if sel.any() else None,equal_mix_brier=float(bl[sel].mean()) if sel.any() else None)
 F=arr('force_reform')[0];K=arr('force_mask')[0];J=arr('reform')[0];OL=arr('old_question')[0];sp=st==1;steps=rd(W/'practice_b'/'done.json');bd=rd(W/'blind'/'done.json');sums=lambda doc:{k:sum(s['counts'].get(k,0) for s in doc['shards']) for k in doc['shards'][0]['counts']}
 hist=readphase('practice_b',('rt',))['rt'];roots0=np.unique(hist);examples={}
 for key,mask in [('main_better',Y(J[...,0])>Y(OL[...,0])),('main_worse',Y(J[...,0])<Y(OL[...,0])),('force_better',Y(F[...,0])>Y(arr('force_old')[0][...,0])),('force_worse',Y(F[...,0])<Y(arr('force_old')[0][...,0])),('veto_reformed_kept',sp&d['change'][...,0]&(F[...,0]!=d['first'][...,0]))]:
  loc=np.argwhere(mask)
  if len(loc):
   i,h=loc[0];examples[key]=dict(root=int(rt[i]),row=int(i),branch=int(h),rules=d['rules'][i],state=st[i,h],first=d['first'][i,h],q=q[i,h,:2,:],pred=d['hJ'][i,h,:2],nom_table=vts[i,h,:2],main=J[i,h],old=OL[i,h],force_new=F[i,h],force_old=arr('force_old')[0][i,h],read=d['sz'][i,h,[6,7],:],future=y[i,h],halves=[k[i,h] for k in halves])
 out=dict(n=n,roots=M,practice_n=len(hist),practice_roots=len(roots0),root_overlap=len(np.intersect1d(roots0,rr)),visits=st.size,first_status=np.bincount(st.ravel(),minlength=3),second_valid=int(va.sum()),practice_elapsed_min=(steps['utc']-rd(W/'practice_b'/'start.json')['utc'])/60,blind_elapsed_min=(bd['utc']-rd(W/'blind'/'start.json')['utc'])/60,practice=sums(steps),blind=sums(bd),routes=stats,comp={a+'-'+b:comp(a,b) for a,b in pairs},questions=plan_counts,sw=(d['sw'].sum(axis=(0,1))).tolist(),sw_after_investigation=(d['sw']*(st>0)[...,None]).sum(axis=(0,1)),opportunities=opps,process_prediction=pred,examples=examples,keep_after_process=dict(nom_diff_mask=int((F[...,2]!=K[...,2]).sum()),pre_diff_mask=int((F[...,3]!=K[...,3]).sum()),actually_retained_proposal=int((va&(F[...,0]==F[...,2])).sum())),model=rd(W/'fit'/'lock.json'))
 wr(W/'result.json',out);print(enc({k:out[k] for k in ('n','roots','first_status','second_valid','practice_elapsed_min','blind_elapsed_min','sw','opportunities')}))
if __name__=='__main__':main()

