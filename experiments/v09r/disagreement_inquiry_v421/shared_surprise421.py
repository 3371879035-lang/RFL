"""Supplement prompted by the named legacy miss (not a selection criterion). No policy or scientific gate.
A response equally unlikely for H and L has little power to distinguish them; was it reproducible or a lucky one-off?"""
from report421 import *
def one(R):
 if not R:return dict(n=0)
 n=len(R);I=np.arange(n);C=[r['card'] for r in R];get=lambda k:np.asarray([c[k] for c in C]);q=get('newq');obs=np.array([r['obs'] for r in R])[I,:,q];v=D[obs[:,0]];hp=get('h5')[I,q,v];lp=get('l')[I,q,v];g=get('g');gg=get('gpost')[I,q,obs[:,0]];both=(np.maximum(hp,lp)<=.05);sim=(abs(np.log(np.maximum(lp,1e-90)/np.maximum(hp,1e-90)))<=np.log(2));Y=np.asarray([r['Yhalf'] for r in R])/16;U=np.concatenate((np.zeros((n,2,1)),Y),-1);future=U[I,:,q+1];base=U[I,:,get('oldstop')+1];act=np.array([r['actions'][0]['new'] for r in R]);actual=U[I,:,act+1];ranked=np.max(get('val'),axis=1)-np.min(get('val'),axis=1)
 def calc(m):
  if not np.any(m):return dict(n=0)
  same=D[obs[:,1:]]==v[:,None];delta=(future-base).mean(1);return dict(n=int(m.sum()),eligible_percent=float(m.mean()),mean_H_likelihood=float(hp[m].mean()),mean_L_likelihood=float(lp[m].mean()),abs_weight_move=float(abs(gg-g)[m].mean()),obs_class_seen_again_count=int(same[m].sum()),other_independent_retests=int(3*m.sum()),other_retest_same_fraction=float(same[m].mean()),would_keep_the_tested_candidate=tally(delta[m]),tested_candidate_better_in_both_halves=int(((future>base).all(1)&m).sum()),real_policy_vs_stop=tally((actual-base).mean(1)[m]),asked_candidate_kept=int(((act==q)&m).sum()),equal_forecast_question_values=int(((ranked<=1e-12)&m).sum()))
 return {k:calc(m) for k,m in [('all',np.ones(n,bool)),('both_rare_any_sign',both),('both_rare_similar_likelihood',both&sim),('both_rare_positive',both&(v>2)),('both_rare_positive_similar_likelihood',both&sim&(v>2)),('both_predict_zero_inquiry_advantage',ranked<=1e-12)]}
if __name__=='__main__':
 o=P/sys.argv[1];z=loadrows(o);dump(o/'common_surprise.json',dict(scope='descriptive, motivated by legacy named case; thresholds are not policy, conditional retest counts are not new seeds',complete=True,strata={k:one([r for r in z if r['inc']==i]) for i,k in [(0,'open'),(1,'supported')]}))
