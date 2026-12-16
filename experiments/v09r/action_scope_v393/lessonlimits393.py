"""Use already paid native next-task slates to distinguish consensus from genuinely solved tasks."""
from lesson_receipt393 import *
def main():
 r=H/'lesson1';truth=js(r/'readback/summary.json');c=js(r/'start.json')['cfg'];D=defaultdict(Counter);X={};per={}
 for i in c['sources']:
  rs=r/str(i);loc=defaultdict(Counter)
  for j in range(4):
   d=rs/f'{j:03}_blind';z=arr(d/'public_first.npz');p=arr(d/'before_lessons.npz');qs=js(d/'questions_and_possible_actions.json');full=js(d/'next_slate.json');rc=js(d/'actual_lessons.json');ac=js(d/'issued_next_actions.json')
   for k in K:
    roots=z[k+'_ids'];base=p[k+'_base'];menu=p[k+'_menu'];dy=p[k+'_delta'];sl=z[k+'_p0'];st=loc[k]
    for row,q in enumerate(qs[k]):
     t=q['t'];s=q['s'];g=int(z[k+'_g'][t]);f=full[k][row];y=score(f['B'],np.array(f['bt'][sl[t]]),g);a=q['no_answer'];bb=int(base[t]);aa=[bb]+np.where(~menu[t])[0].tolist();vals=dy[t,aa].copy();vals[0]=0;inds=np.array(aa)[np.argmax(vals,axis=0)];cons=bool(np.all(inds==inds[0]));assert cons== (not q['expert_disagreement']);possible=bool(max(y[aa])>y[a]);all4=bool(max(y)>y[a]);offered=int(ac[k][row]['decision_value']['a']);v=q['positive_value'];st.update(n=1,consensus=int(cons),consensus_and_actual_improvable=int(cons and possible),improvable_among_allowed=int(possible),improvable_among_any4=int(all4),no_positive_value_but_improvable=int(not v and possible),actually_improvable_and_value_positive=int(v and possible),actually_improvable_and_benefited=int(possible and y[offered]>y[a]),no_possible_improvement_but_harmed=int(not possible and y[offered]<y[a]),no_positive_value_steps_spent=int(rc[k][row]['decision_value']['receipt']['bill']) if not v else 0)
     if cons and possible and k not in X:
      X[k]=dict(source=i,panel=j,goal=g,source_root=int(roots[s]),target_root=int(roots[t]),target_allowed=aa,four_best=inds.tolist(),old=bb,reference=f['B'],target_terminals=f['bt'][sl[t]],true_better=[v for v in aa if y[v]>y[a]],original_values=vals.T.tolist(),lesson=q['decision_value'])
  per[i]=loc
  for k,st in loc.items():D[k].update(st)
 for k in K:assert D[k]['n']==truth['actions'][k+'/decision_value']['n']
 put(r/'limits.json',dict(total=D,by_source=per,consensus_counterexamples=X))
if __name__=='__main__':main()
