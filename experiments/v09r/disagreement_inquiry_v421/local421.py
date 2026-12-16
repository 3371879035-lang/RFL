from report421 import *
def assess(rows,own):
 if not rows:return dict(n=0)
 n=len(rows);I=np.arange(n);z=[r['card'] for r in rows];a=lambda k:np.asarray([p[k] for p in z]);j=a('newq');s=a('first');obs=np.asarray([r['obs'][0] for r in rows])[I,j];v=D[obs];nh=np.asarray([own[(r['i'],r['w'],r['k'],r['u'])] for r in rows]);rep=nh[I,j];Y=np.array([r['Yhalf'] for r in rows])/16;U=np.c_[np.zeros(n),Y.mean(1)];y=U[I,j+1];g=a('g');gg=a('gpost')[I,j,obs];H=a('H')[I,j,obs,j];L=a('L')[I,j,obs,j];mix=a('post')[I,j,obs,j];m0=a('pre')[I,j];ac={nm:np.asarray([r['actions'][0][nm] for r in rows]) for nm in z[0]['arms']};oldq=a('oldq');contrast=(j!=oldq)
 # The between-two-questions preference is evaluated on genuinely tried outcome for each separate one-ticket branch, final action value measured in a new sample.
 peer=np.where(j==s,ac['other'],ac['repeat']);emp_pref=U[I,ac['new']+1]-U[I,peer+1];V=a('val');pred=V[I,j]-V[I,1-j];H0=a('hpre')[I,j];L0=a('lpre')[I,j];bestH=(H0-y)**2<(L0-y)**2;bestL=(L0-y)**2<(H0-y)**2
 def select(mask):
  if not mask.any():return dict(n=0)
  m=mask;av=lambda t:float(t[m].mean());delta=gg-g;at_split=m&contrast
  return dict(n=int(m.sum()),ask_previously_wrong_first=int((m&(j==s)&(DU[a('firstobs')]<0)).sum()),switch_question_vs_old=int(at_split.sum()),mean_previous_trials=av(rep),w_before=av(g),w_after=av(gg),mean_abs_shift=av(abs(delta)),post_mse=dict(mix=av((mix-y)**2),history=av((H-y)**2),local=av((L-y)**2),no_update=av((m0-y)**2)),more_local_helps_number=int((bestL&m).sum()),more_history_helps_number=int((bestH&m).sum()),trust_direction_correct=int((((delta>1e-9)&bestL)|((delta< -1e-9)&bestH))[m].sum()),pure_weight_changed_action=tally((U[I,ac['new']+1]-U[I,ac['new_fixedtrust']+1])[m]),n_changed_by_pure_weight=int((m&(ac['new']!=ac['new_fixedtrust'])).sum()),read_changed_action=int((m&(ac['new']!=ac['new_mask'])).sum()),q_vs_old_same_reader=tally((U[I,ac['new']+1]-U[I,ac['oldQ_newRead']+1])[m]),realized_own_minus_other_question=tally(emp_pref[m]),pred_own_minus_other=av(pred))
 return {name:select(mask) for name,mask in [('no_own_example',rep==0),('at_least_one_own',rep>0),('both_sides_already_observed',nh.min(1)>0),('repeat_first',j==s),('try_other',j!=s),('changed_question',contrast)]}
def run(o):
 rows=loadrows(o);own={};bins={}
 for r in rows:bins.setdefault((r['i'],r['w'],r['k']),[]).append(r)
 for (i,w,k),rs in bins.items():
  d=read(o/'capture'/str(i)/f'window_{w}_{k}'/'records.json')
  for r in rs:
   u=r['u'];v=d['rows'][u];ta=r['tar'];ids=[v[key] for key in ('q','a','b')]+[ta[v['side19']]];own[i,w,k,u]=[ids.count(q) for q in ta]
 result={k:assess([r for r in rows if r['inc']==t],own) for t,k in ((0,'open'),(1,'supported'))};dump(o/'own_evidence.json',dict(complete=True,results=result,protocol=sha(P/'LOCAL_EVIDENCE.md')));print(result['open'])
if __name__=='__main__':run(P/sys.argv[1])
