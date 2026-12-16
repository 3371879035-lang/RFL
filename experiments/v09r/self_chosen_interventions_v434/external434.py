"""Fixed independent C archive; outcomes from unselected routes never enter a branch."""
from history434 import *
from deploy434 import Ensemble,realize
def cases():
 d,sz=loadgroups('C');R=np.random.default_rng(434792);out=[]
 for i,rt in enumerate(d['ids']):
  q=R.integers(2);o=R.permutation(24);first=o[:2];slots=o[2:7];fu=o[7:23];v=d['Y'][i];yd=SWAP[v] if q else v
  if np.any(np.diff(VEC[yd[first],:2],axis=1)!=0):continue
  a=d['Z'][i];x=features(d['E'][i],d['G'][i],q,a[first[0],0],a[first[0],1+q],a[first[1],0],a[first[1],1+q]);s=orientation(d['S'][i,slots],q);m=d['M'][i,slots].astype(int);m=4*(m%4)+m//4 if q else m;out.append((x,s,int(R.integers(5)),yd[slots],m,yd[fu],int(rt)))
 return out,sz
def metrics(net,lst):
 sums={s:np.zeros(3) for s in ['chosen','uniform','chosen_terminal','no_pair']};changed=0
 for x,s,un,y,m,fu,rt in lst:
  tk,look=net.ticket(x,s,un);h=signs(fu.reshape(2,8));acts={}
  for nm in ('chosen','uniform','chosen_terminal','no_pair'):
   view='uniform' if nm=='uniform' else 'chosen';dd=tk['views'][view]['d'];v,H,vt,ht=look[view];yi,mi=y[dd],m[dd]
   if nm=='no_pair':p=np.array(tk['prior']);a=tk['prior_act']
   elif nm=='chosen_terminal':p=ht[yi];a=tk['views'][view]['terminal_acts'][yi]
   else:p=H[yi,mi];a=tk['views'][view]['acts'][yi][mi]
   acts[nm]=a;yy=VEC[fu];vv=yy[:,2*(a-1):2*a].mean(0) if a else np.zeros(2);sums[nm]+=[-np.log(np.maximum(p[np.arange(4)[None,:],h],1e-300)).mean(),*vv]
  changed+=int(acts['chosen']!=acts['uniform'])
 return dict(arms={nm:dict(nll=float(v[0]/len(lst)),net=float((v[1]-v[2])/len(lst))) for nm,v in sums.items()},different_final=changed)
def opportunity(net,lst):
 # Offline only. All five paired outcomes exist in the old archive; conceal the four unchosen from every evaluated actor.
 # This answers whether the menu had any consequential choice; the hindsight best is not a deployable policy.
 from deploy434 import act
 c=np.zeros(5,int);sumval=np.zeros(3);rescues=0
 for x,s,un,y,m,fu,rt in lst:
  w,L=net.law(x,s);post=np.stack([w*L[j,:,y[j],m[j]] for j in range(5)]);post/=post.sum(1,keepdims=True);actions=act(post@net.V);held=VEC[fu].mean(0);U=np.r_[0,held[0]-held[1],held[2]-held[3]];vv=U[actions];prior=int(act(w@net.V));terminal=len(set(y.tolist()))>1;wit=len(set(m.tolist()))>1
  c+=[terminal,wit,len(set(zip(y.tolist(),m.tolist())))>1,len(set(actions.tolist()))>1,len(set(vv.tolist()))>1];sumval+=[vv.min(),vv.mean(),vv.max()];rescues+=int(any((a!=prior and U[a]>U[prior]) for a in actions))
 return dict(n=len(lst),at_least_two_terminal_receipts=int(c[0]),at_least_two_process_receipts=int(c[1]),at_least_two_joint_receipts=int(c[2]),routes_could_change_action=int(c[3]),routes_could_change_held_mean=int(c[4]),any_route_could_improve_over_prior=rescues,hindsight_min_uniform_max=(sumval/len(lst)).tolist(),uses_counterfactuals_only_for_description=True)
if __name__=='__main__':
 o=HERE/'fit';fit=read(o/'done.json');lst,num=cases();rr={};seen={}
 for nm,paths in [(str(t),[o/r['file'] for r in fit['rows'] if r['limit']==t]) for t in (60,180,600)]+[('deployed',[o/r['file'] for r in fit['selected']])]:
  k=tuple(map(str,paths))
  if k not in seen:seen[k]=metrics(Ensemble(paths),lst)
  rr[nm]=seen[k]
 po=opportunity(Ensemble([o/r['file'] for r in fit['selected']]),lst)
 write(HERE/'external.json',dict(roots=num['C'],natural_two_ties=len(lst),results=rr,opportunity=po,code=sha(Path(__file__)),comment='same two 8-trial blocks across snapshots, no external selection; C is an older benchmark, not the new field.'))
