from report421 import *
def check(z):
 if not z:return dict(n=0)
 n=len(z);I=np.arange(n);u=np.concatenate((np.zeros((n,2,1)),np.asarray([r['Yhalf'] for r in z])/16),-1);a=np.asarray([[[r['actions'][t][nm] for t in range(4)] for nm in ('repeat','other')] for r in z]);R=u[I[:,None,None,None],np.arange(2)[None,:,None,None],(a+1)[:,None,:,:]];G=R[:,:,1]-R[:,:,0];g=G.mean(1);s=np.array([r['first'] for r in z]);q=np.array([r['card']['newq'] for r in z])!=s;common=a[:,0,0]==a[:,1,0];obs=g[:,0];nq=q.astype(int);best=np.maximum(0,obs)-obs*nq;success=np.zeros((2,4));changed=[];rep_ok=[];allloss=[];sw=[]
 for h in range(2):
  for t in range(4):
   tgt=G[:,h,:][:,np.arange(4)!=t].mean(1);other=G[:,1-h,t];x=np.where(tgt==0,nq,(tgt>0).astype(int));success[h,t]=((x-nq)*other).mean();changed.append(int(np.sum(x!=nq)));on=(tgt!=0)&(other!=0)
   rep_ok.append(dict(n=int(on.sum()),same_sign=int(((tgt*other>0)&on).sum())));allloss.append(float(np.mean(abs(other))));sw.append(float(x.mean()))
 return dict(n=n,primary_both_questions_same_action=int(common.sum()),different_action_but_equal_32=int((~common&(obs==0)).sum()),different_32=int((obs!=0).sum()),primary_asked_better=int((((obs>0)&q)|((obs<0)&~q)).sum()),primary_missed_better=int((best>0).sum()),primary_perfect_posthoc_gap=float(best.mean()),primary_empirical_max_scope='knows both receipts and future, not attainable by the actor',out_of_tape_and_future_half=dict(advantage_over_actual_ask=success.tolist(),mean=float(success.mean()),flips_vs_actor=changed,sign_replication=rep_ok),four_tapes_fraction_other_would_beat_repeat=(g>0).mean(0).tolist())
if __name__=='__main__':
 o=P/sys.argv[1];z=loadrows(o);out={k:check([r for r in z if r['inc']==i]) for i,k in [(0,'open'),(1,'supported')]};dump(o/'opportunity.json',dict(complete=True,result=out,protocol=sha(P/'OPPORTUNITY.md')));print(out)
