from source422 import P22,read,sha,dump,np,json,gzip,sys,Counter
from public422 import FN
from actor422 import format_rule
def rows(o):
 rr=[]
 for s in read(o/'audit.json')['workers']:
  f=o/'stored'/f"{s['i']}.json.gz";assert sha(f)==s['sha']
  with gzip.open(f,'rt',encoding='utf8') as g:rr.extend(json.load(g))
 return rr
def dif(v):
 v=np.asarray(v);return dict(n=len(v),mean=float(v.mean()),better=int((v>0).sum()),worse=int((v<0).sum()),equal=int((v==0).sum())) if len(v) else dict(n=0,mean=None)
def analysis(R,bd):
 if not R:return dict(n=0)
 n=len(R);I=np.arange(n);J=I[:,None];ts=np.arange(4);C=[r['card'] for r in R];get=lambda n:np.asarray([p[n] for p in C]);s=get('first');j=get('j');q=get('q');v4=get('v4');base=get('base');H=np.asarray([r['Yhalf'] for r in R])/16;Uh=np.concatenate((np.zeros((n,2,1)),H),2);U=Uh.mean(1);u0=U[I,base+1];NN=get('own');rare=np.maximum(get('h'),get('l'))<=.05;src=np.array([r['i'] for r in R]);ar=np.array([len(p['mine']) for p in C]);premask=np.asarray([r['obs'] for r in R]);allsteps=np.asarray([r['cost'] for r in R]);common=np.array([r['common4_cost'] for r in R]);A={};Q={};STEP={};pay={};armdata={}
 for a in C[0]['arms']:
  act=A[a]=np.array([[t[a] for t in r['actions']] for r in R]);qa=Q[a]=np.array([p['arms'][a][0] for p in C]);STEP[a]=allsteps[J,ts,qa[:,None]];pa=pay[a]=U[J,act+1]
  armdata[a]=dict(ask_other=int((qa!=j).sum()),adopt=int((act[:,0]>=0).sum()),steps=int(STEP[a][:,0].sum()),primary_vs_V421_stop=dif(pa[:,0]-u0),four=(pa-u0[:,None]).mean(0).tolist())
 def compare(x,y,mask=None):
  ix=I if mask is None else I[mask]
  if not len(ix):return dict(n=0)
  d=(pay[x]-pay[y])[ix];aa=A[x][ix,0];bb=A[y][ix,0];h=Uh[ix,:,aa+1]-Uh[ix,:,bb+1];eq=(STEP[x][ix,0]==STEP[y][ix,0]);return dict(**dif(d[:,0]),question_changed=int((Q[x][ix]!=Q[y][ix]).sum()),changed=int((aa!=bb).sum()),halves=h.mean(0).tolist(),four=d.mean(0).tolist(),equal_steps=dif(d[eq,0]),by_source={str(k):float(d[src[ix]==k,0].mean()) for k in np.unique(src[ix])})
 c4=np.array([r['common4_cost'] for r in R])
 pairs=[('new','null'),('new','sameq_mask_condition'),('new','sameq_null_retrained'),('new','sameq_frozen_confidence'),('new','sameq_no_receipt'),('new','sameq_placebo'),('new','placebo'),('new','always_other'),('new','always_other_initial'),('new','always_repeat'),('new','newq_empirical'),('new','uniform_empirical'),('new','nullq_newread'),('nullq_newread','null')]
 comp={a+'--'+b:compare(a,b) for a,b in pairs}
 bidx={m:np.array([[t[m] for t in r['bits']] for r in R]) for m in ('mine','placebo')};B=bidx['mine'][J,ts,q[:,None]];V=premask[J,ts,q[:,None]];PH=get('p');PM=get('pm');G=get('g');GP=get('gp')[J,q[:,None],B,V];sur=np.maximum(get('h'),get('l'))
 def forecast_score(prob,bits):
  selected=prob[I,q];pv=selected.sum(1);pb=selected.sum(2);basep=pv[J,V];b=bidx[bits][J,ts,q[:,None]];joint=selected[J,b,V];cp=joint/np.maximum(pb[J,b],1e-25);lr=np.log(np.maximum(cp,1e-25)/np.maximum(basep,1e-25));cv=selected[J,b]/np.maximum(pb[J,b,None],1e-25);delta=(((pv[:,None]-np.eye(5)[V])**2-(cv-np.eye(5)[V])**2).sum(-1));return lr,delta,basep,cp
 ll,br,bp,cp=forecast_score(PM,'mine');rawll,_,_,_=forecast_score(PH,'mine');ppll,ppbr,_,_=forecast_score(get('plpm'),'placebo')
 def describe(mask):
  ix=I[mask]
  if not len(ix):return dict(n=0)
  d=GP[ix,0]-G[ix];ads=pay['new'][ix,0]-pay['sameq_mask_condition'][ix,0];ch=A['new'][ix,0]!=A['sameq_mask_condition'][ix,0];o=(Q['new'][ix]!=j[ix]);rules={tuple(tuple(it) for it in C[a]['mine']) for a in ix};bb=B[ix,0].astype(bool);sign=ll[ix,0]
  return dict(n=len(ix),nonempty=int((ar[ix]>0).sum()),conjunction=int((ar[ix]==2).sum()),distinct_syntax=len(rules),verify_matched=int(bb.sum()),common_budget4=int(c4[ix].sum()),new_vs_null=compare('new','null',mask),incremental_condition=compare('new','sameq_mask_condition',mask),actual_trust=compare('new','sameq_frozen_confidence',mask),vs_other_question=compare('new','always_other',mask),vs_emp=compare('new','newq_empirical',mask),preweight=float(G[ix].mean()),postweight=float(GP[ix,0].mean()),mean_abs_move=float(abs(d).mean()),up=int((d>1e-9).sum()),down=int((d< -1e-9).sum()),log_gain_nats=float(sign.mean()),realized_positive_log_evidence=int((sign>1e-9).sum()),realized_negative_log_evidence=int((sign< -1e-9).sum()),raw_rule_loggain=float(rawll[ix,0].mean()),brier_gain=float(br[ix,0].mean()),placebo_loggain=float(ppll[ix,0].mean()),placebo_brier_gain=float(ppbr[ix,0].mean()),four_loggain=ll[ix].mean(0).tolist(),four_placebo_gain=ppll[ix].mean(0).tolist(),loggain_by_source={str(k):float(ll[ix[src[ix]==k],0].mean()) for k in np.unique(src[ix])},both_signed_positive=int((v4[ix]>2).sum()),choose_other=int(o.sum()),effect_matched=dif(ads[bb]),effect_not_matched=dif(ads[~bb]),action_changes_and_support=int((ch&(sign>1e-9)).sum()),action_changes_and_counterevidence=int((ch&(sign< -1e-9)).sum()))
 masks=dict(all=np.ones(n,bool),both_surprised=rare,not_both_surprised=~rare,rare_with_own=rare&(NN>0),rare_with_no_own=rare&(NN==0),no_own=NN==0,has_own=NN>0,conjunction=ar==2,single=ar==1,no_rule=ar==0)
 splits={k:describe(v) for k,v in masks.items()}
 # Same number of other questions in each public source/window/track group: shuffle only which case gets it, integrate all permutations.
 groups={}
 for ix,r in enumerate(R):groups.setdefault((r['i'],r['k'],r['w']),[]).append(ix)
 gp=pay['always_other']-pay['always_repeat'];freq={};sel={}
 for arm in ('new','nullq_newread'):
  switch=(Q[arm]!=j);rate=np.empty(n)
  for ids in groups.values():rate[ids]=switch[ids].mean()
  fr=pay['always_repeat']+rate[:,None]*gp;assert np.allclose(pay[arm],pay['always_repeat']+switch[:,None]*gp);freq[arm]=fr;sel[arm]=pay[arm]-fr
 fd=freq['new']-freq['nullq_newread'];ad=sel['new']-sel['nullq_newread'];assert np.max(abs(fd+ad-(pay['new']-pay['nullq_newread'])))<1e-10
 common_budget={}
 for arm in ('null','always_other','uniform_empirical'):
  order=sorted(I,key=lambda t:(R[t]['i'],R[t]['w'],R[t]['k']!='U'));sx=STEP['new'][order,0];sy=STEP[arm][order,0];budget=int(min(sx.sum(),sy.sum()));ax=np.cumsum(sx)<=budget;ay=np.cumsum(sy)<=budget;ga=(pay['new'][order,0]-u0[order])*ax-(pay[arm][order,0]-u0[order])*ay
  common_budget[arm]=dict(cap=budget,complete=[int(ax.sum()),int(ay.sum())],cost=[int(sx[ax].sum()),int(sy[ay].sum())],gain=float(ga.mean()))
 def example(t):
  r=R[t];c=C[t];v=V[t,0];b=B[t,0];test=q[t];sel=PM[t,test];cond=np.divide(sel,sel.sum(1,keepdims=True),out=np.zeros_like(sel),where=sel.sum(1,keepdims=True)>0);return dict(i=r['i'],w=r['w'],k=r['k'],u=r['u'],id=r['id'],base=r['base'],own=c['own'],anchor_sign=int(v4[t]-2),p_H=c['h'],p_L=c['l'],rule=format_rule(c['mine'],bd.features,bd.cuts),q=int(test),anchor=j[t].item(),P_condition=float(sel[1].sum()),expected_signed_if_false=float(cond[0]@np.arange(-2,3)),expected_signed_if_true=float(cond[1]@np.arange(-2,3)),observed_b=bool(b),observed_signed=int(v-2),odds_evidence_log=float(rawll[t,0]),g_before=float(G[t]),g_after=float(GP[t,0]),new_action=int(A['new'][t,0]),no_condition_action=int(A['sameq_mask_condition'][t,0]),equal_budget_null_action=int(A['null'][t,0]),post_scores=c['post'][test][b][v],future_halves=H[t].tolist())
 ex={};ds=pay['new'][:,0]-pay['sameq_mask_condition'][:,0]
 for name,mask,score in [('rare_better',rare&(ds>0),ds),('rare_worse',rare&(ds<0),-ds),('better',ds>0,ds),('worse',ds<0,-ds),('rare_counterevidence',rare&(ar>0)&(rawll[:,0]<-1e-6),-rawll[:,0]),('rare_support',rare&(ar>0),rawll[:,0])]:
  if mask.any():ex[name]=example(np.where(mask,score,-np.inf).argmax())
 return dict(n=n,common_t4_steps=int(common.sum()),arms=armdata,comparisons=comp,groups=splits,assignment=dict(frequency_component=fd.mean(0).tolist(),case_component=ad.mean(0).tolist(),new_over_equal_frequency=sel['new'].mean(0).tolist()),common_step_caps=common_budget,examples=ex)
def main(o):
 from actor422 import Bank
 B=Bank(P22/'bank'/'memory.npz');Z=rows(o);r={name:analysis([t for t in Z if t['inc']==i],B) for i,name in enumerate(['open','supported'])}
 dump(o/'result.json',dict(complete=True,source=sha(o/'audit.json'),analysis=sha(P22/'report422.py'),result=r));print([(k,v['n'],v.get('comparisons',{}).get('new--null')) for k,v in r.items()])
if __name__=='__main__':main(P22/sys.argv[1])
