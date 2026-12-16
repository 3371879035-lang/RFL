"""Interpret only locked outcomes. Confirmatory probes are post-lock diagnostics, never a new live policy."""
import numpy as np
from collections import Counter
CHANNELS=['热量','进料读数','当前工单距截止时刻的时间','当前工单剩余工作量','已就绪工单数','已就绪工单的剩余总工作量','距下一批工单到达的时间','按时与完好状态的组合读数']
def language(s):
 for j,n in enumerate(CHANNELS,1):s=s.replace('公开通道'+str(j),n)
 return s
def rich(rows,beta):
 rows=[r for r in rows if r['tie']]
 if not rows:return dict(n=0)
 ct=Counter();a=[];fl=[];y=[];g=[]
 for r in rows:
  c=r['forecast'];d=r['decision'];p=np.array(c['pr']);u=np.array(c['u']);h=r['check_H'];m=d['old'];s0=int(p.argmax());s1=d['winner']
  if s1 is not None:
   typ='reinforced' if s0==s1 else 'from_undetermined' if s0==2 else 'reversed_between_named';ct[typ]+=1
   if h==s1:ct[typ+'_matches_check']+=1
   if typ=='reversed_between_named' and s0==h:ct['reversed_away_from_check']+=1
  a.append(float(u[h]-np.dot(p,u)));fl.append(m);y.append(np.array(r['halves'])/16);g.append(bool(c['can']))
 a=np.asarray(a);m=np.asarray(fl);y=np.asarray(y);g=np.asarray(g)
 def result(z):
  if not np.any(z):return None
  M=m[z];A=a[z];Y=y[z];F=M+beta*A;D=(F>0).astype(int)-(M>0).astype(int);target=Y.mean(1)
  return dict(n=int(z.sum()),simulated_changed=int((D!=0).sum()),paired_future_difference=float(np.mean(D*target)),half_differences=(D[:,None]*Y).mean(0).tolist(),direct_mse=float(((target-M)**2).mean()),diagnostic_mse=float(((target-F)**2).mean()),cov_term=float(np.mean(A*(target-M))))
 return dict(n=len(rows),supported_relative_to_prior_mode=ct,future_process_label_diagnostic=dict(note='Post-lock four-draw fingerprint inserted for diagnosis only; neither deployable nor an oracle bound.',all_ties=result(np.ones(len(rows),bool)),pre_separable=result(g)))
