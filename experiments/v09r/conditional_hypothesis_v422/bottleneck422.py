"""Post-hoc question/access/readout decomposition, unchanged frozen policy. No new training/rollout."""
from report422 import rows
from named422 import *
def one(r):
 c=r['card'];q=c['q'];j=c['j'];base=c['base'];U=np.r_[0,np.asarray(r['Yhalf']).sum(0)/32];act=r['actions'][0];a=act['new'];o=act['always_other' if q==j else 'always_repeat'];assert a==act['always_repeat' if q==j else 'always_other']
 menu=lambda x:sorted({-1,base,x});mx=U[np.array(menu(q))+1].max();allmax=U.max();chosen=U[a+1];dt=U[o+1]-chosen;Mi=np.asarray(c['pm'])
 def priorroute(x):
  ar=c['arms']['always_repeat' if x==j else 'always_other'];assert ar[0]==x;rt=np.asarray(ar[1]);p=Mi[x];assert abs(p.sum()-1)<1e-6
  varying=len(set(rt[p>1e-12]))>1
  return varying,float(p[rt!=base].sum())
 v1,a1=priorroute(q);v0,a0=priorroute(1-q)
 return dict(rare=max(c['h'],c['l'])<=.05,access=float(allmax-mx),read=float(mx-chosen),both=float(allmax-chosen),paired_other=float(dt),paired_act=bool(o!=a),possible=v1,possible_either=v1 or v0,expect_move=a1,expect_move_other=a0,actual_move=a!=base)
def agg(rr):
 if not rr:return dict(n=0)
 d={k:np.array([r[k] for r in rr]) for k in rr[0]};return dict(n=len(rr),menu_excludes_a_strictly_better=int((d['access']>0).sum()),within_menu_missed=int((d['read']>0).sum()),some_fullmenu_missed=int((d['both']>0).sum()),mean_fullmenu_gap=float(d['both'].mean()),mean_gap_due_access=float(d['access'].mean()),mean_gap_within_asked_menu=float(d['read'].mean()),other_question_true_decision_diff=int(d['paired_act'].sum()),other_question_physically_better=int((d['paired_other']>0).sum()),other_question_physically_worse=int((d['paired_other']<0).sum()),other_question_mean_gain=float(d['paired_other'].mean()),other_question_total_possible_positive=float(np.maximum(0,d['paired_other']).sum()),chosen_policy_constant_across_all_possible_replies=int((~d['possible']).sum()),both_questions_policy_constant=int((~d['possible_either']).sum()),chosen_expected_p_leave_incumbent=float(d['expect_move'].mean()),other_expected_p_leave_incumbent=float(d['expect_move_other'].mean()),actual_leave_t4_incumbent=int(d['actual_move'].sum()))
def named_alternative():
 z=read(P22/'historical'/'named.json');old=read(V20/'historical'/'result.json')['named'];i,k,w,u=[old[n] for n in ('i','k','w','u')];fo=V19/'exam1'/'capture'/str(i)/f'window_{w}_{k}';RR,_,ms,_=frames(fo,k);r=read(fo/'records.json')['rows'][u];R=RR[int(u.split(':')[0])];ps=programs(r['opts']);tr=R[k,r['first'][0]][0][9];cx,x=encode(tr,r['g'],r['opts'],ps);root,px,stats=pack(r,cx,x,ps);s=r['side19'];o=r['obs19'];ta=targets(r);B=Bank(P22/'bank'/'memory.npz');p=parents(oldactor(False),learned(False),loader(False),weights421(False),B,root[None],px[:2][None],stats[None],np.array([int(r['base']>=0)]),np.array([s]),np.array([o]))[0];t4=r['second19'][0];g=ta[p['J']];card=issue(B,p,token(t4,g),process(t4,g),fitted(False),0);q=card['q'];assert q==z['q_relative']
 lo=next(ix for ix,a in ms if a[0]=='read19' and a[1]==u and a[2]==4);hi=next(ix for ix,a in ms if a[0]=='read19' and a[1]==u and a[2]==5);t5=r['second19'][1];ct=verify_trip(R,k,r,t5,ps,5,lo,hi,'exam_pair19');yy,bb,ac=pay(t5,{'tar':ta},card,B);out={}
 for a in (0,1):
  m='always_repeat' if a==card['j'] else 'always_other';b=bb['mine'][a];v=yy[a];out[str(a)]=dict(chosen=a==q,actual_signed=v-2,satisfied=b,kept=ac[m],steps=ct[ta[s if a==0 else 1-s]],future_estimates=card['post'][a][b][v])
 return dict(id=z['id'],both_issued_before_future=True,t5=out,future_halves=z['future_halves'])
if __name__=='__main__':
 o=P22/'exam1';rr=rows(o);out={}
 for i,k in enumerate(('open','supported')):
  z=[one(r) for r in rr if r['inc']==i];out[k]={'all':agg(z),'joint_surprise':agg([r for r in z if r['rare']]),'rare_with_fullmenu_headroom':agg([r for r in z if r['rare'] and r['both']>0])}
 v=named_alternative();dump(o/'bottleneck.json',dict(complete=True,scope='post hoc diagnosis only; includes hindsight 32-run menu values and otherwise unasked real t5; no policy saw them',source=sha(o/'audit.json'),result=out,historical=v));print(out['open']['joint_surprise'],v)
