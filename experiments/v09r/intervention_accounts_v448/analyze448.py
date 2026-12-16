from world448 import *
from practice_extended448 import ARMS
from learner448 import load_data
class Cluster:
 def __init__(self,rt):
  self.u,self.i=np.unique(rt,return_inverse=True);self.R=np.random.default_rng(4480216).integers(len(self.u),size=(3000,len(self.u)),dtype='i4')
 def ci(self,x,g=None):
  x=np.asarray(x,float);g=np.ones(len(x),bool) if g is None else np.asarray(g,bool)
  if not g.any():return None
  n=np.bincount(self.i[g],minlength=len(self.u));t=np.bincount(self.i[g],weights=x[g],minlength=len(n));v=t/np.maximum(n,1);den=(n>0)[self.R].sum(1);m=v[self.R].sum(1)[den>0]/den[den>0];return [float(v[n>0].mean()),*np.quantile(m,[.025,.975]).tolist()]
def errors(p,chk,hold):
 n=len(p);a=np.arange(n);cols=np.asarray([relevant(int(q)) for q in hold]);hist=np.stack([(chk//3==s).mean(1) for s in range(6)],-1);pr=p[a[:,None],cols];y=hist[a[:,None],cols];bs=(1+(pr**2-2*pr*y).sum(-1)).mean(-1);ce=-(y*np.log(pr.clip(1e-12))).sum(-1).mean(-1);return bs,ce
def main():
 keys=('rt','br','rules','F','Y','reserve','check','q','c','s','fee','whole','nom','fin','rho','mov','unevid','pred','pred0','ante','mode_vals','modes','rival','rival_actions','certs','dist','expected_gain','rev_on','C1','C2','sourcebill');d=load_data('field',keys);rt=d['rt'];N=len(rt);a=np.arange(N);R=Cluster(rt);m={};arms={};com={};cNames=['future_x1000','area256_x1000','steps','time_better','xBrier','xLog'];Y=d['Y'].mean(1);hl=[d['Y'][:,i::2,:].mean(1) for i in (0,1)];F=d['F'];rawY=Y[a,F]
 for j,k in enumerate(ARMS):
  q=d['q'][:,j];nom=d['nom'][:,j];fin=d['fin'][:,j];fee=d['fee'][:,j]+d['whole'][:,j];end=np.minimum(fee,256);y=Y[a,fin];pr=d['pred'][:,j];bs,ce=errors(pr,d['check'],d['reserve']);b0,c0=errors(d['pred0'][:,j],d['check'],d['reserve']);hit=(hl[0][a,fin]>hl[0][a,F])&(hl[1][a,fin]>hl[1][a,F]);v=dict(future_x1000=1000*y,area256_x1000=1000*(rawY*end+(256-end)*y)/256,steps=fee,time_better=np.where(hit,end,256),xBrier=-1000*bs,xLog=-1000*ce);m[k]=v;arms[k]=dict(nominate_alternative=int((nom!=F).sum()),changed_action=int((fin!=F).sum()),accepted_outcome_counts=[int(((fin!=F)&cond).sum()) for cond in (y>rawY,y==rawY,y<rawY)],trials_chosen=np.bincount(q+1,minlength=7),price=R.ci(fee),xBrier_gain=None if k.startswith('legacy') else R.ci(1000*(b0-bs)),xLog_gain=None if k.startswith('legacy') else R.ci(1000*(c0-ce)),before_brier_x1000=None if k.startswith('legacy') else R.ci(1000*b0),after_brier_x1000=None if k.startswith('legacy') else R.ci(1000*bs),against_incumbent_future=R.ci(1000*(y-rawY)),against_incumbent_area=R.ci(v['area256_x1000']-1000*rawY))
 def compare(l,r):
  g=d['fin'][:,ARMS.index(l)]!=d['fin'][:,ARMS.index(r)];dz=m[l]['future_x1000']-m[r]['future_x1000'];v={k:R.ci(m[l][k]-m[r][k]) for k in m[l] if not (k.startswith('x') and ('legacy' in l or 'legacy' in r))};return dict(paired=v,changed_question=int(np.any(np.stack([d[z][:,ARMS.index(l)]!=d[z][:,ARMS.index(r)] for z in ('q','c')]),axis=0).sum()),changed_nominee=int((d['nom'][:,ARMS.index(l)]!=d['nom'][:,ARMS.index(r)]).sum()),changed_final=int(g.sum()),better_equal_worse=[int((g&h).sum()) for h in (dz>0,dz==0,dz<0)])
 for k in ARMS:
  if k!='self':com['self - '+k]=compare('self',k)
 for l,r in [('rich_self','sparse_self'),('rich_self','rich_ordinary'),('sparse_self','masked'),('proposed_account','parent_account'),('adopted_account','parent_account')]:com[l+' - '+r]=compare(l,r)
 for k in ARMS:
  if k.startswith('legacy'):continue
  j=ARMS.index(k);q=d['q'][:,j];is_edge=np.isin(q,EDGE);same=np.array([x in EDGE and (P[int(x)][0]^P[int(x)][1])==(P[int(y)][0]^P[int(y)][1]) for x,y in zip(q,d['reserve'])]);early=np.isin(q,EDGE[:2]);b0,_=errors(d['pred0'][:,j],d['check'],d['reserve']);b1,_=errors(d['pred'][:,j],d['check'],d['reserve']);arms[k]['transfer']={lab:dict(n=int(g.sum()),gain=R.ci(1000*(b0-b1),g)) for lab,g in [('same_edit_other_background',is_edge&same),('earlier_edit_to_later',is_edge&~same&early),('later_edit_to_earlier',is_edge&~same&~early),('two_edit_or_no_probe',~is_edge)]}
 j=0;q=d['q'][:,j];cc=d['c'][:,j];s=d['s'][:,j];u,v=d['modes'].T;oo=np.log(d['ante'][a,u]/d['ante'][a,v]);new=oo+d['rho'][:,j];flip=d['rival']&((oo>=0)!=(new>=0));proc=d['certs'];pm=proc.argmax(-1);acc=d['fore'] if 'fore' in d else None;be,ce=errors(d['pred'][:,0],d['check'],d['reserve']);before,_=errors(d['pred0'][:,0],d['check'],d['reserve']);gap=1000*(before-be);bits=np.isin(q,EDGE);shock=pm[:,0]!=pm[:,1];info=dict(rival=int(d['rival'].sum()),single_edit=int(bits.sum()),both_rival_and_single=int((bits&d['rival']).sum()),modal_predictions_disagree=int((d['rival']&shock).sum()),posterior_pair_reversals=int(flip.sum()),mean_process_TV=R.ci(d['dist'],d['rival']),effect_zero=int((s%3==1).sum()),mean_weight_motion=R.ci(d['mov'][:,0]),terminal_ties_gain=R.ci(gap,s%3==1),crossgain_modal_disagreement=R.ci(gap,shock&d['rival']),history_feature_cost_common_mean=R.ci(d['C1']+d['C2']+d['sourcebill']))
 sample={};ix_mask=ARMS.index('masked');fy=Y[a,d['fin'][:,0]]-Y[a,d['fin'][:,ix_mask]]
 for key,mask in [('first_testable',d['rival']&bits&shock),('belief_flip',flip&bits),('final_help',fy>0),('final_hurt',fy<0)]:
  ii=np.flatnonzero(mask)
  if len(ii):
   i=int(ii[0]);sample[key]=dict(rt=int(rt[i]),br=int(d['br'][i]),edit=[P[int(q[i])],d['rules'][i]],observe=desc(int(cc[i])),cat=int(s[i]//3),end_sign=int(s[i]%3)-1,modes=d['modes'][i],recommendations=d['rival_actions'][i],claimed_process=proc[i],previous_odds=float(np.exp(oo[i])),new_odds=float(np.exp(new[i])),reserve_pair=P[int(d['reserve'][i])],cross_brier_delta=float(gap[i]),before=int(F[i]),nom=int(d['nom'][i,0]),retained=int(d['fin'][i,0]),masked_retained=int(d['fin'][i,ix_mask]),natural_means=Y[i])
 tr={};seen=[]
 for p in ('discover','active_a','active_b','field'):
  o=ROOT/p;done0=rd(o/'done.json');ct=sum((Counter(q['counts']) for q in done0['shards']),Counter());rs=set()
  for sh in done0['shards']:
   with np.load(o/('batch_%d.npz'%sh['i'])) as z:rs.update(map(int,z['rt']))
  seen.append(rs);tr[p]=dict(minutes=(done0['utc']-rd(o/'start.json')['utc'])/60,rows=sum(q['rows'] for q in done0['shards']),roots=len(rs),counts=ct)
 assert not any(x&y for i,x in enumerate(seen) for y in seen[i+1:])
 pm=rd(ROOT/'amendment'/'lock.json');gate=rd(ROOT/'adoption.json');readers=rd(ROOT/'readers'/'lock.json');fit={x:rd(ROOT/x/'lock.json') for x in ('basis','round_a','round_b')};out=dict(cases=N,roots=len(R.u),phases=tr,no_shared_used_roots=True,root_bootstrap=3000,info=info,arms=arms,contrasts=com,examples=sample,amendment=pm,gate=gate,fit=fit,readers=readers);wr(ROOT/'result.json',out);print(enc(dict(eligible=N,roots=len(R.u),self=arms['self']['xBrier_gain'],versus_ordinary=com['self - ordinary'],rich_sparse=com['rich_self - sparse_self']['paired'],adopted=gate['adopted'])),flush=True)
if __name__=='__main__':main()

