from pathlib import Path
import json,sys,hashlib
from collections import Counter,defaultdict
import numpy as np
P=Path(__file__).resolve().parent
def j(p):return json.loads(p.read_bytes())
def freeze(p,v):
 with p.open('x',encoding='utf8') as f:json.dump(v,f,ensure_ascii=False,indent=1,allow_nan=False,default=lambda x:x.tolist())
def rr(c):return {k:v/c['n'] for k,v in c.items() if k!='n'}
def main():
 out=P/sys.argv[1];dst=P/sys.argv[2];s=j(dst/'summary.json');acc=defaultdict(Counter);up=Counter();kc=Counter();wk=[];best=Counter();history=Counter()
 for i in [o['i'] for o in s['sources']]:
  md=out/'models'/str(i);tk={k:np.asarray([]) for k in 'UT'}
  meta=j(md/'exit.json')
  for k,(a,b) in meta['histories'].items():history['warm_failures']+=a;history['course_bank_failures']+=b
  for d in sorted((out/'capture'/str(i)).glob('*_blind')):
   co=j(d/'issued_courses.json')
   for k in 'UT':
    sel=int(np.argmax(co[k]['forecast']))+2;windows=[]
    for r in j(d/(k+'_cases.json')):
     if 'students' not in r:continue
     v=r['future'];truth=np.eye(4)[[a['y']['4'][0] for a in v]].mean(0)
     grade=lambda q:sum(a['y'][str(q)][1] for a in v)/len(v)
     ceiling=max(0,max(grade(q) for q in range(4)));up['n']+=1;up['has_help']+=ceiling>0;up['no_help']+=ceiling==0;up['ceiling']+=ceiling
     pp=r['students'];vec=np.array([pp[str(n)]['loss'] for n in range(2,8)]);windows.append(vec)
     for nam,slot in r['arms'].items():
      a=pp[str(slot)];nom=a['nom'];prior=np.asarray(a['pre']);de=np.asarray(a['post'])-prior;actual=grade(nom);dirterm=2*(truth-prior)@de;move=de@de;gain=a['before_loss']-a['loss'];assert abs(dirterm-move-gain)<2e-11
      c=acc[nam];c['n']+=1;c['alignment']+=float(dirterm);c['shift_cost']+=float(move);c['pre_post_improvement']+=float(gain)
      c['toward']+=gain>1e-12;c['away']+=gain< -1e-12;c['stationary']+=abs(gain)<=1e-12;c['average_l1_move']+=float(abs(de).sum())
      c['nominated_helps']+=actual>0;c['offered_helps_denied']+=actual>0 and not a['keep'];c['rejected_worse']+=actual<0 and not a['keep']
      c['could_help_not_nominated']+=ceiling>0 and actual<=0;c['info_changed_nom']+=a['without']!=nom
      c['counterfactual_mask_nom_adv']=c.get('counterfactual_mask_nom_adv',0)+actual-grade(a['without'])
      if a['without']!=nom:c['better_revised_nom']+=actual>grade(a['without']);c['worse_revised_nom']+=actual<grade(a['without'])
      if nam=='learned':
       kc['diagnostic_triggered']+=r['observed'][str(a['q'])][0]!=0
       kc['diagnostic_visible_changed']+=r['observed'][str(a['q'])][0]==3
       kc['diagnostic_terminal_changed']+=r['observed'][str(a['q'])][1]!=0
       kc['confirm_terminal_changed']+=r['confirmed'][str(nom)][1]!=0
       kc['confirmed_worse']+=r['confirmed'][str(nom)][1]<0
    if windows:
     vals=np.mean(windows,axis=0);rank=int(np.sum(vals<vals[sel-2]-1e-12));n=len(windows);smart=vals[sel-2];wk.append({'i':i,'k':k,'wave':d.name,'n':n,'selected':sel-2,'rank':rank+1,'random_exact_minus_learn':float(vals.mean()-smart),'best_possible_minus_uniform':float(vals.mean()-vals.min())})
     best['waves']+=1;best['chosen_best_wave']+=rank==0;best['chosen_above_uniform']+=smart<vals.mean()
     best['chosen_below_uniform']+=smart>vals.mean()
 bounds={k:{'sum':dict(v),'mean':rr(v)} for k,v in acc.items()}
 freeze(dst/'mechanism.json',dict(expected_uniform=wk,courses=best,roles=bounds,opportunity=up,practice=kc,historical=history))
if __name__=='__main__':main()

