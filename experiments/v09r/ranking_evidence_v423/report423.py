from source423 import *
from actor423 import ranks,ORD
from actor422 import format_rule
def allrows(o):
 rr=[]
 for wk in read(o/'audit.json')['workers']:
  f=o/'stored'/f"{wk['i']}.json.gz";assert sha(f)==wk['sha']
  with gzip.open(f,'rt',encoding='utf8') as g:rr+=json.load(g)
 return rr
def gap(x):
 x=np.asarray(x);return dict(mean=float(x.mean()),better=int((x>0).sum()),worse=int((x<0).sum()),equal=int((x==0).sum()))
def analyze(R,B):
 n=len(R)
 if not n:return {'n':0}
 c=[r['card'] for r in R];I=np.arange(n);J=I[:,None];T=np.arange(4);get=lambda k:np.asarray([t[k] for t in c]);base=get('base');q=get('q');j=get('j');rare=np.maximum(get('hv'),get('lv'))<=.05;oldlocks=get('oldlocks');newlocks=get('newlocks');locked=(oldlocks[:,0]!=-9)&(oldlocks[:,0]==oldlocks[:,1]);fixed=(newlocks[:,0]!=-9)&(newlocks[:,0]==newlocks[:,1]);Q={};A={};score={};S={};h=np.asarray([r['Yhalf'] for r in R])/16;u0=h.mean(1);u=np.column_stack((np.zeros(n),u0));hf=np.concatenate((np.zeros((n,2,1)),h),2);hs=ranks(h).mean(1);init=u[I,base+1];cost=np.asarray([r['cost'] for r in R]);bits=np.asarray([r['bits'] for r in R]);ob=np.asarray([r['obs'] for r in R]);src=np.array([r['i'] for r in R]);armdata={}
 for k in c[0]['arms']:
  Q[k]=np.array([a['arms'][k][0] for a in c]);A[k]=np.array([[a[k] for a in r['actions']] for r in R]);score[k]=u[J,A[k]+1];S[k]=cost[J,T,Q[k][:,None]];armdata[k]=dict(q_other=int((Q[k]!=j).sum()),adopt=int((A[k][:,0]>=0).sum()),steps=int(S[k][:,0].sum()),vs_t4=gap(score[k][:,0]-init),four=(score[k]-init[:,None]).mean(0).tolist())
 chosen=A['new'][:,0];M=get('mass')[I,q];H=get('posterior')[I,q];mu=get('mu')[I,q];p=get('pi');scoeff=get('sg')[I,q];sg=(M[...,None]*H).sum(1)/M.sum(1)[:,:,None];b=bits[J,T,0,q[:,None]];v=ob[J,T,q[:,None]];post=H[J,b,v];sgpost=sg[J,v];pred=mu[J,b,v];sp=scoeff[J,v];signal=ob[J,T,q[:,None]];choses=[a['rule'][a['q']] for a in c];has=np.array([bool(r) for r in choses]);ar=np.array([len(r) for r in choses]);srcid=np.asarray([r['id'] for r in R])
 def improvements(x,y,ix):
  d=(score[x]-score[y])[ix];a=A[x][ix,0];b0=A[y][ix,0];hal=hf[ix,:,a+1]-hf[ix,:,b0+1];ds=hf[ix,:,:].mean(1).max(1);old=score[y][ix,0];new=score[x][ix,0];return dict(n=len(ix),**gap(d[:,0]),action_changed=int((a!=b0).sum()),q_changed=int((Q[x][ix]!=Q[y][ix]).sum()),halves=hal.mean(0).tolist(),four=d.mean(0).tolist(),previous_fullmenu_suboptimal=int((old<ds).sum()),old_wrong_new_best=int(((old<ds)&(new==ds)).sum()),old_best_new_wrong=int(((old==ds)&(new<ds)).sum()),by_source={str(i):d[src[ix]==i,0].mean() for i in np.unique(src[ix])})
 def ll(post):return (hs[:,None,:]*np.log(np.maximum(1e-16,post))).sum(-1)
 lpost=ll(post);lsg=ll(sgpost);lprior=ll(np.broadcast_to(p[:,None,:],post.shape));brier=((sgpost-hs[:,None])**2-(post-hs[:,None])**2).sum(-1)
 de=(sp-u0[:,None,:])**2-(pred-u0[:,None,:])**2;selde=de[J,T,q[:,None]];dp=np.sum(abs(post-sgpost),-1)/2;predsign=M[J,b,v]/np.maximum(M.sum(2)[J,b],1e-20);basign=M.sum(1)[J,v];llsign=np.log(np.maximum(predsign,1e-18)/np.maximum(basign,1e-18))
 # Score an ordering from a different half of held practice; no inference method saw either.
 def group(ix):
  if not len(ix):return {'n':0}
  ids=I[ix];names=['old','sameq_mask','sameq_noreceipt','sameq_onlyprocess','sameq_trainedsign','sign','incident','sameq_incident','newq_old','oldq_new','repeat','other','empirical','sameq_empirical'];comp={k:improvements('new',k,ids) for k in names};qalt=np.where(q==j,score['other'][:,0],score['repeat'][:,0]);delta=qalt-score['new'][:,0];eligible=np.array([u[i,1+np.array(sorted({-1,int(base[i]),int(q[i])}))].max() for i in ids]);nei=score['sameq_mask'][ids,0];ne=score['new'][ids,0];pre=(A['new'][ids,0]!=A['sameq_noreceipt'][ids,0]);return dict(n=len(ids),unique_ids=len(np.unique(srcid[ids])),old_hard_locked=int(locked[ids].sum()),new_hard_locked=int(fixed[ids].sum()),old_locked_now_not=int((locked[ids]&~fixed[ids]).sum()),frozen_choice_would_not_depend_on_any_new_receipt=int(fixed[ids].sum()),nonempty_rules=int(has[ids].sum()),conjunctions=int((ar[ids]==2).sum()),match=int(b[ids,0].sum()),condition_rank_loggain=float((lpost-lsg)[ids,0].mean()),receipt_rank_loggain=float((lpost-lprior)[ids,0].mean()),rank_gain_four=(lpost-lsg)[ids].mean(0).tolist(),rank_brier_gain=float(brier[ids,0].mean()),on_tested_action_future_mse_gain=float(selde[ids,0].mean()),on_tested_action_mse_four=selde[ids].mean(0).tolist(),mean_condition_only_rank_mass_moved=float(dp[ids,0].mean()),condition_t5_symbol_loggain=float(llsign[ids,0].mean()),change_due_entire_receipt=int(pre.sum()),best_in_legal_wrong_to_right_due_condition=int(((nei<eligible)&(ne==eligible)).sum()),best_in_legal_right_to_wrong_due_condition=int(((nei==eligible)&(ne<eligible)).sum()),vs=comp,decomposition=dict(condition=float((score['new']-score['sameq_mask'])[ids,0].mean()),symbol=float((score['sameq_mask']-score['sameq_noreceipt'])[ids,0].mean()),prior_question_vs_old=float((score['sameq_noreceipt']-score['old'])[ids,0].mean()),question_only_new_reader=float((score['new']-score['oldq_new'])[ids,0].mean())),actual_alternate_question=gap(delta[ids]))
 groups={k:group(np.flatnonzero(vv)) for k,vv in dict(all=I>=0,joint_surprise=rare,not_joint_surprise=~rare,old_locked=locked,rare_old_locked=rare&locked,old_not_locked=~locked,no_direct=get('own')==0,has_direct=get('own')>0).items()}
 cap={}
 for k in ['old','sign','empirical','sameq_mask']:
  ix=sorted(I,key=lambda t:(R[t]['i'],R[t]['w'],R[t]['k']!='U'));a1=S['new'][ix,0];a2=S[k][ix,0];C=int(min(a1.sum(),a2.sum()));m1=a1.cumsum()<=C;m2=a2.cumsum()<=C;cap[k]=dict(cap=C,new_complete=int(m1.sum()),ref_complete=int(m2.sum()),paid=[a1[m1].sum(),a2[m2].sum()],new_minus_ref=float(((score['new'][ix,0]-init[ix])*m1-(score[k][ix,0]-init[ix])*m2).mean()))
 ds=(score['new']-score['old'])[:,0];db=(score['new']-score['sameq_mask'])[:,0];dn=(score['new']-score['sameq_noreceipt'])[:,0]
 def example(t):
  r=R[t];ca=c[t];qq=q[t];v0=v[t,0];bt=b[t,0];return dict(i=r['i'],k=r['k'],w=r['w'],u=r['u'],id=r['id'],rare=bool(rare[t]),old_locked=bool(locked[t]),oldlocks=ca['oldlocks'],newlocks=ca['newlocks'],rule=format_rule(ca['rule'][qq],B.features,B.cuts),q=qq,j=j[t],q_old=ca['oldq'],anchor_signed=ca['v4'],p_h=ca['hv'],p_l=ca['lv'],signed=v0-2,observed_b=bt,prior=ca['u'],sign_only=sp[t,0].tolist(),with_condition=pred[t,0].tolist(),P_rank_prior=ca['pi'],P_rank_sign_only=sgpost[t,0].tolist(),P_rank_observed=post[t,0].tolist(),original_t4=ca['base'],old=int(A['old'][t,0]),new=int(chosen[t]),masked=int(A['sameq_mask'][t,0]),noreceipt=int(A['sameq_noreceipt'][t,0]),future_halves=h[t].tolist(),new_minus_old=ds[t],new_minus_mask=db[t],new_minus_no_receipt=dn[t])
 ex={}
 for nm,ms,x in [('rare_locked_process_help',rare&locked&(db>0),db),('rare_locked_rescued',rare&locked&(ds>0),ds),('rare_locked_harmed',rare&locked&(ds<0),-ds),('rare_locked_still_missed',rare&locked&(u.max(1)>score['new'][:,0]),u.max(1)-score['new'][:,0]),('process_help',db>0,db),('process_harm',db<0,-db),('little_credit_large_update',rare,dp[:,0])]:
  if ms.any():ex[nm]=example(np.where(ms,x,-np.inf).argmax())
 return dict(n=n,arms=armdata,groups=groups,step_cap=cap,examples=ex)
if __name__=='__main__':
 o=P23/sys.argv[1];R=allrows(o);B=Bank(P22/'bank'/'memory.npz');out={k:analyze([r for r in R if r['card']['inc']==i],B) for i,k in enumerate(('open','supported'))};dump(o/'result.json',dict(complete=True,source=sha(o/'audit.json'),analysis=sha(P23/'report423.py'),result=out));print([(k,z['n']) for k,z in out.items()])
