from source421 import P,read,dump,sha,json,gzip,np,sys
from actor421 import DU,VAL,D
def loadrows(o):
 rr=[]
 for s in read(o/'audit.json')['workers']:
  f=o/'stored'/f"{s['i']}.json.gz";assert sha(f)==s['sha']
  with gzip.open(f,'rt',encoding='utf8') as g:rr.extend(json.load(g))
 return rr
def tally(x):
 x=np.asarray(x);return dict(improved=int((x>0).sum()),hurt=int((x<0).sum()),same=int((x==0).sum()),gain=float(x.mean()) if len(x) else None)
def group(Z):
 if not Z:return dict(n=0)
 n=len(Z);I=np.arange(n);O=np.asarray([r['obs'] for r in Z]);cost=np.asarray([r['steps'] for r in Z]);Y=np.asarray([r['Yhalf'] for r in Z])/16;U=np.concatenate((np.zeros((n,2,1)),Y),2);u=U.mean(1);raw=[r['card'] for r in Z];cc=lambda k:np.asarray([r[k] for r in raw]);stop=cc('oldstop');base=u[I,stop+1];qb={};acts={};pay={};steps={};oo=cc('oldq');nq=cc('newq');f=cc('first');gm=cc('g');gpost=cc('gpost');sids=np.array([r['i'] for r in Z]);wids=np.array([r['w'] for r in Z]);tracks=np.array([r['k'] for r in Z]);h=cc('h5');l=cc('l');pr=cc('p');mu=cc('post');j=I[:,None]
 for nm in raw[0]['arms']:
  qb[nm]=np.array([c['arms'][nm][0] for c in raw]);acts[nm]=a=np.asarray([[z[nm] for z in r['actions']] for r in Z]);pay[nm]=u[j,a+1];steps[nm]=cost[j,np.arange(4),qb[nm][:,None]]
 def compare(x,y,mask=None):
  keep=I if mask is None else I[mask]
  if not len(keep):return dict(n=0)
  d=(pay[x]-pay[y])[keep];a=acts[x][keep,0];b=acts[y][keep,0];eq=steps[x][keep,0]==steps[y][keep,0];near=lambda idx:float(d[idx,0].mean()) if np.any(idx) else None
  # Equal steps subset is descriptive, since realized trajectory length is post-action.
  both=U[keep,:,a+1]-U[keep,:,b+1];return dict(n=len(keep),questions_differ=int((qb[x][keep]!=qb[y][keep]).sum()),action_changes=int((a!=b).sum()),**tally(d[:,0]),change_but_equal=int(((a!=b)&(d[:,0]==0)).sum()),halves=both.mean(0).tolist(),retests=d.mean(0).tolist(),four_mean=float(d.mean()),equal_steps=dict(n=int(eq.sum()),**tally(d[eq,0])),by_source={str(src):near(sids[keep]==src) for src in np.unique(sids[keep])},by_track={t:near(tracks[keep]==t) for t in np.unique(tracks[keep])})
 by={}
 for nm,a in acts.items():
  v=pay[nm][:,0];dh=U[I,:,a[:,0]+1]-U[I,:,stop+1];by[nm]=dict(ask_other=int((qb[nm]!=f).sum()),adopt=int((a[:,0]>=0).sum()),cost=int(steps[nm][:,0].sum()),primary_vs_stop=tally(v-base),halves=dh.mean(0).tolist(),retest=(pay[nm]-base[:,None]).mean(0).tolist())
 pairs=[('new','old'),('new','oldQ_newRead'),('newQ_oldRead','old'),('new','newQ_oldRead'),('oldQ_newRead','old'),('new','new_fixedtrust'),('new','new_mask'),('new','oldQ_emp'),('new','newQ_emp'),('new','plain_practice'),('new','plainQ_newRead'),('new','max_disagree'),('new','repeat'),('new','other')]
 comparisons={x+'--'+y:compare(x,y) for x,y in pairs}
 # Fixed different readers, same true question: no off-policy propensity or future enters the actual actuator.
 q=nq;actual=O[I,0,q];v=D[actual];post=mu[I,q,actual];pre=cc('pre');future=Y.mean(1);gd=gpost[I,q,actual];delta=gd-gm
 hp=h[I,q];lp=l[I,q];ep=np.eye(5)[v];mp=pr[I,q]@np.eye(5)[D];lik=np.log(np.maximum(lp[I,v],1e-90)/np.maximum(hp[I,v],1e-90))
 expected=gm*lp[I,v]/(gm*lp[I,v]+(1-gm)*hp[I,v]);assert np.max(abs(expected-gd))<2e-7
 eh=(cc('hpre')[I,q]-future[I,q])**2;el=(cc('lpre')[I,q]-future[I,q])**2
 hpost=cc('H')[I,q,actual];lpost=cc('L')[I,q,actual]
 def bp(p):return float(((p-ep)**2).sum(1).mean())
 def mse(v):return float(np.mean((v[I,q]-future[I,q])**2))
 nz=np.abs(delta)>1e-9;sa=eh-el
 credibility=dict(pre=float(gm.mean()),post=float(gd.mean()),mean_abs_delta=float(abs(delta).mean()),mean_delta=float(delta.mean()),up=int((delta>1e-9).sum()),down=int((delta< -1e-9).sum()),mean_delta_if_local_closer=float(delta[sa>1e-9].mean()) if np.any(sa>1e-9) else None,mean_delta_if_history_closer=float(delta[sa< -1e-9].mean()) if np.any(sa< -1e-9) else None,up_when_local_closer=int(((delta>0)&(sa>0)).sum()),down_when_history_closer=int(((delta<0)&(sa<0)).sum()),comparable=int((nz&(abs(sa)>1e-9)).sum()),weight_shift_times_advantage=float((delta*sa).mean()),calibration_post_identity=float(abs(expected-gd).max()),signed_receipt_brier=dict(history=bp(hp),local=bp(lp),mixture=bp(mp)),asked_future_mse=dict(prior=mse(pre),post=mse(post),H=mse(hpost),L=mse(lpost),fixed=mse(gm[:,None]*lpost+(1-gm[:,None])*hpost)))
 eligible=cc('rights').astype(bool);acc=cc('access');inf=cc('read');oldmask=eligible.copy();oldmask[I,oo]=True;newmask=eligible.copy();newmask[I,nq]=True
 def inert(mask):
  if not mask.any():return dict(n=0)
  better=future>base[:,None];good=better&newmask;bef=better&oldmask;nh=np.any((future>base[:,None])&newmask&~oldmask,axis=1)&mask;lost=np.any(better&oldmask&~newmask,axis=1)&mask
  a=acts['new'][:,0];bb=acts['old'][:,0];return dict(n=int(mask.sum()),question_changed=int((mask&(nq!=oo)).sum()),old_eligible_better=int((mask&bef.any(1)).sum()),new_eligible_better=int((mask&good.any(1)).sum()),any_better=int((mask&better.any(1)).sum()),gain_eligibility=int(nh.sum()),lost_eligibility=int(lost.sum()),actually_kept_newly_available_better=int((nh&(a==nq)).sum()),changed_vs_stop=int((mask&(a!=stop)).sum()),vs_stop=tally((pay['new'][:,0]-base)[mask]),vs_old=compare('new','old',mask))
 split=(nq!=oo);casein=cc('old_null').astype(bool);strong=cc('v420_both_inert').astype(bool);sel={'unresponsive_old_V418':inert(casein),'unresponsive_old_V420_both_questions':inert(strong),'negative_then_positive_same':inert((nq==f)&(DU[cc('firstobs')]<0)&(DU[actual]>0))}
 dgacc=acc[I,nq]-acc[I,oo];dginfo=inf[I,nq]-inf[I,oo];mechanism=dict(change_question=int(split.sum()),new_gives_new_right=int((~eligible[I,nq]).sum()),old_gives_new_right=int((~eligible[I,oo]).sum()),changed_with_new_right=int((split&~eligible[I,nq]).sum()),changed_lost_right=int((split&~eligible[I,oo]).sum()),split_vs_old_readerfixed=compare('new','oldQ_newRead',split),pred_access_diff_on_switch=float(dgacc[split].mean()) if split.any() else None,pred_info_diff_on_switch=float(dginfo[split].mean()) if split.any() else None,zero_value_ties=int((abs(cc('val')[:,1]-cc('val')[:,0])<=1e-12).sum()),positive_forecast_max_marginal_error=float(cc('eq').max()),target_groups=sel)
 # Examples not selected to fit: largest disagreement in realized utility vs old; first by stored order on exact ties.
 gains=pay['new'][:,0]-pay['old'][:,0]
 def example(ix):
  r=Z[ix];qq=int(q[ix]);q0=int(oo[ix]);o=int(actual[ix]);y=int(DU[o]);return dict(source=r['i'],track=r['k'],window=r['w'],case=r['u'],root=r['id'],first=int(f[ix]),old_question=q0,question=qq,first_result=int(DU[r['firstobs']]),result=y,likelihood_ratio=float(np.exp(lik[ix])),H_predicts_result=float(hp[ix,v[ix]]),L_predicts_result=float(lp[ix,v[ix]]),local_before=float(gm[ix]),local_after=float(gd[ix]),pre=pre[ix].tolist(),post=post[ix].tolist(),access=acc[ix].tolist(),info=inf[ix].tolist(),old_act=int(acts['old'][ix,0]),new_act=int(acts['new'][ix,0]),oldQ_newRead_act=int(acts['oldQ_newRead'][ix,0]),new_fixedtrust_act=int(acts['new_fixedtrust'][ix,0]),Yhalves=Y[ix].tolist(),actual_advantage=float(gains[ix]))
 examples={}
 for nm,mask,score in [('gain',gains>0,gains),('loss',gains<0,-gains),('changed_question_gain',split&(pay['new'][:,0]>pay['oldQ_newRead'][:,0]),pay['new'][:,0]-pay['oldQ_newRead'][:,0]),('changed_question_loss',split&(pay['new'][:,0]<pay['oldQ_newRead'][:,0]),pay['oldQ_newRead'][:,0]-pay['new'][:,0]),('relative_odds_changed_action',acts['new'][:,0]!=acts['new_fixedtrust'][:,0],abs(delta))]:
  if mask.any():examples[nm]=example(int(np.where(mask,score,-np.inf).argmax()))
 return dict(n=n,arms=by,comparisons=comparisons,applicability=credibility,decisions=mechanism,examples=examples)
def main(o):
 rows=loadrows(o);outs={k:group([r for r in rows if r['inc']==i]) for i,k in [(0,'open'),(1,'supported')]};summary=dict(complete=True,arms=outs,versions={n:sha(P/n) for n in ['report421.py']});dump(o/'result.json',summary)
 for k,v in outs.items():
  if v['n']:print(k,v['n'],v['comparisons']['new--old'],v['applicability'])
if __name__=='__main__':main(P/sys.argv[1])
