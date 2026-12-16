"""Post-result diagnostic: distinguish lack of legal opportunity, insensitivity, and bad ranking.
No new thresholds, policy edits, parameter fits or new interactions."""
from report420 import *
def go(Z):
 if not Z:return dict(n=0)
 n=len(Z);I=np.arange(n);os=np.array([r['obs'][0] for r in Z]);j=np.array([r['card']['ask'] for r in Z]);s=np.array([r['card']['first'] for r in Z]);first=np.array([r['card']['firstobs'] for r in Z]);H=np.asarray([r['Yhalf'] for r in Z])/16@VAL;U=np.c_[np.zeros(n),H.mean(1)];uh=np.concatenate((np.zeros((n,2,1)),H),axis=2);ca=[r['card'] for r in Z];A=np.array([r['actions'][0]['new'] for r in Z]);B=np.array([r['actions'][0]['empirical'] for r in Z]);old=np.array([r['actions'][0]['old'] for r in Z]);st=np.array([r['card']['oldstop'] for r in Z]);legal=np.array([c['allowed'] for c in ca]);pred=np.c_[np.zeros(n),np.array([c['new_c'][o] for c,o in zip(ca,os)])@VAL];gap=pred[I,A+1]-pred[I,B+1];dif=U[I,A+1]-U[I,B+1];assert np.min(gap)>-3e-8;all_delta=float(dif.mean())
 def part(mask):
  ix=np.flatnonzero(mask)
  if not len(ix):return dict(n=0)
  x=dif[ix];g=gap[ix];return dict(n=len(ix),counts=count(x),actual_mean=float(x.mean()),total=float(x.sum()),predicted_gap_mean=float(g.mean()),predicted_gap_median=float(np.median(g)),gap_quartiles=np.quantile(g,[0,.25,.5,.75,1]).tolist(),future_halves=[float(np.sum(uh[ix,k,A[ix]+1]-uh[ix,k,B[ix]+1])) for k in (0,1)],new_preferred_both_halves=int(((uh[ix,:,A[ix]+1]-uh[ix,:,B[ix]+1])>0).all(1).sum()))
 zones={k:part(idx) for k,idx in [('new_only_adopts',(A>=0)&(B<0)),('empirical_only_adopts',(A<0)&(B>=0)),('choose_different_candidates',(A>=0)&(B>=0)&(A!=B)),('agree',A==B)]};assert sum(v.get('total',0) for v in zones.values())==dif.sum()
 def locked(mask):
  ix=np.flatnonzero(mask)
  if not len(ix):return dict(n=0)
  rt=np.array([c['routes']['new'] for c in ca])[ix];p=np.array([c['new_p'] for c in ca])[ix];U0=U[ix,st[ix]+1];v=U[ix,1:];anypos=(v>U0[:,None]);each=(H[ix]>uh[ix,:,st[ix]+1][:,:,None]).all(1);cap=legal[ix];actual_changes=A[ix]!=old[ix];op=(1*(rt!=st[ix,None])*p).sum(1);geo=U[ix,j[ix]+1]-U0;A4=np.array([[t['new'] for t in Z[b]['actions']] for b in ix]);D=U[ix[:,None],A4+1]-U0[:,None]
  return dict(n=len(ix),new_permitted_to_change_on_any_of_eight=int((rt!=st[ix,None]).any(1).sum()),expected_count_given_new_signal_forecast=float(op.sum()),new_changed_on_actual_primary=int(actual_changes.sum()),new_changed_on_any_of_four=int((A4!=st[ix,None]).any(1).sum()),four_effect_sum=float(D.mean(1).sum()),candidate_better_than_stop_on_32=int(anypos.any(1).sum()),legal_candidate_better_on_32=int((anypos&cap).any(1).sum()),same_legal_candidate_better_in_both_halves=int((each&cap).any(1).sum()),paid_candidate_better_than_stop_on_32=int((geo>0).sum()),would_keep_paid_unconditionally=dict(mean=float(geo.mean()),counts=count(geo)))
 return dict(n=n,total_gap_vs_empirical=all_delta,disagreements=zones,old_unresponsive=locked(np.asarray([c['old_null'] for c in ca])),negative_then_positive=locked((j==s)&(DU[first]<0)&(DU[os]>0)))
if __name__=='__main__':
 o=P20/'exam1';z=readrows(o);out={name:go([r for r in z if r['card']['inc']==h]) for name,h in [('open',0),('supported',1)]};dump(o/'decision_gap.json',out);print(encode_json(out['open']))

