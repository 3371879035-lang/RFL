"""Post-hoc 2x2 use identical real final trial; cross only the pre-trial value and posterior delta, never fit on blind."""
from report423 import *
def run(r):
 c=r['card'];q=c['q'];base=c['base'];pre=[np.asarray(c['old_u']),np.asarray(c['u'])];oldpost=np.asarray(c['old_mu']);newpost=np.asarray(c['mu']);Y=np.array(r['Yhalf'])/16;U=np.r_[0,Y.mean(0)];legal=np.array(sorted({-1,q,base}));loc=lambda a:legal[np.r_[0,a][legal+1].argmax()];acts=[];rewards=[];margins=[];preds=[]
 for ti,a in enumerate(r['actions']):
  v=r['obs'][ti][q];br,bi=(x[q] for x in r['bits'][ti]);po=[oldpost[q,bi,v],newpost[q,br,v]];de=[po[i]-pre[i] for i in (0,1)];w=np.array([loc(po[0]),loc(pre[0]+de[1]),loc(pre[1]+de[0]),loc(po[1]),loc(pre[0]),loc(pre[1])]);assert w[0]==a['newq_old'] and w[3]==a['new'] and w[5]==a['sameq_noreceipt'];acts.append(w);rewards.append(U[w+1]);best=w[3];vals=np.sort(np.r_[0,po[1]][legal+1]);margins.append(vals[-1]-vals[-2]);preds.append(0 if best<0 else po[1][best])
 return dict(inc=c['inc'],rare=max(c['hv'],c['lv'])<=.05,locked=c['oldlocks'][0]!=-9 and c['oldlocks'][0]==c['oldlocks'][1],act=np.array(acts),rew=np.array(rewards),pre=pre,delta=de,margin=margins[0],selected_est=preds[0],Y=np.column_stack((np.zeros(2),Y)),base=base,q=q)
def calc(rs):
 if not rs:return dict(n=0)
 a=np.array([x['act'] for x in rs]);g=np.array([x['rew'] for x in rs]);u=np.array([x['Y'] for x in rs]);I=np.arange(len(a));base=np.array([r['base'] for r in rs]);common=u[I,:,base+1].mean(1);n=len(I);st={}
 for i,k in enumerate(['old_both','old_prior_new_delta','new_prior_old_delta','new_both','old_no_receipt','new_no_receipt']):
  d=g[:,:,i]-g[:,:,0];st[k]=dict(adopt=int((a[:,0,i]>=0).sum()),vs_old=gap(d[:,0]),vs_t4=float((g[:,0,i]-common).mean()),vs_old_four=d.mean(0).tolist())
 q=np.array([r['q'] for r in rs]);ap=np.array([r['pre'] for r in rs]);marg=np.array([r['margin'] for r in rs]);est=np.array([r['selected_est'] for r in rs]);z=(a[:,0,0]<0)&(a[:,0,3]>=0);v=a[z,0,3];pi=I[z];ret=g[z,0,3];yh=u[pi,:,v+1];me=est[z];adv={}
 if len(pi):
  adv=dict(n=len(pi),true_mean=float(ret.mean()),estimated_mean=float(me.mean()),estimated_median=float(np.median(me)),predicted_advantage_median=float(np.median(marg[z])),observed_positive=int((ret>0).sum()),observed_negative=int((ret<0).sum()),observed_zero=int((ret==0).sum()),both_half_means_zero=int((yh==0).all(1).sum()),already_chosen_without_receipt=int((a[z,0,5]==v).sum()),old_prior_for_new_choice_mean=float(ap[pi,0,v].mean()),new_prior_for_new_choice_mean=float(ap[pi,1,v].mean()))
 return dict(n=n,methods=st,new_edit_where_old_kept_original=adv,old_edit_where_new_kept_original=int(((a[:,0,0]>=0)&(a[:,0,3]<0)).sum()),allocated_prior_shapley_vs_old=float((.5*((g[:,0,2]-g[:,0,0])+(g[:,0,3]-g[:,0,1]))).mean()),allocated_delta_shapley_vs_old=float((.5*((g[:,0,1]-g[:,0,0])+(g[:,0,3]-g[:,0,2]))).mean()))
if __name__=='__main__':
 o=P23/'exam1';z=[run(r) for r in allrows(o)];out={}
 for i,k in enumerate(('open','supported')):
  g=[r for r in z if r['inc']==i];out[k]={'all':calc(g),'rare':calc([r for r in g if r['rare']]),'rare_old_locked':calc([r for r in g if r['rare'] and r['locked']])}
 dump(o/'swap.json',dict(complete=True,scope='post hoc diagnosis only. Fixed actual V423 question, same signed real verification and legal actions. Diagonal must reproduce both originals. No training, new experiment or independently validated hybrid.',source=sha(o/'audit.json'),result=out));print(out['open']['all'])
