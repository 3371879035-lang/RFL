"""Read all four actual t5 requests at each untouched D start. Opportunity is an observer-only question, not learner input."""
from pathlib import Path
from collections import Counter,defaultdict
import argparse,json,numpy as np
R=Path(__file__).resolve().parent
def js(p):return json.loads(p.read_text(encoding='utf8'))
def save(p,v):
 with p.open('x',encoding='utf8') as f:json.dump(v,f,ensure_ascii=False)
def utility(b,z,g):return -1 if b&~z else int(bool(z&~b&g))
def main():
 pp=argparse.ArgumentParser();pp.add_argument('--wire',action='store_true');r=R/('signed_wire1' if pp.parse_args().wire else 'signed1');assert js(r/'exit.json')['complete'];C=js(r/'start.json')['cfg'];dest=r/'action_gap';dest.mkdir();O=defaultdict(Counter);ex={}
 for i in C['sources']:
  o=defaultdict(Counter)
  for panel in range(C['blind_panels']):
   p=r/str(i)/f'{panel:03}_blind';yg=js(p/'whole_policy_realizations.json');actual=js(p/'received_then_committed.json');service=js(p/'ordinary_service.json');gen=str(js(p/'complete_reaction_plans.json')['generation'])
   with np.load(p/'public_before.npz') as z:
    for k in ('U','T'):
     with np.load(p/(k+'_plan_before_first_action.npz')) as f:tab=f[gen+'_process_value']
     act=actual[k];cod=act['actual_code'][gen];P=act['prefix'];sel=act['final_commands_before_outcome']['live'];q=o[k]
     for h,row in enumerate(yg[k]):
      nom=P[h]['natural']
      if nom<0:continue
      g=int(z[k+'_g'][h]);b=service[k][h]['prior']['bit'];obs={int(a):ep['bit'] for a,ep in row['branches'].items()};delta=np.array([utility(b,obs[a],g)-utility(b,obs[nom],g) for a in range(4)]);adv=tab[h,cod[h]];ch=sel[h];alts=[a for a in range(4) if a!=nom];best=max(alts,key=lambda a:adv[a]);could=delta.max()>0;did=delta[ch]>0;missed=could and not did;top=delta[best]>0;loss=delta[ch]<0
      assert ch==(int(adv.argmax()) if adv.max()>0 else nom)
      q.update(n=1,opportunity=int(could),actual_help=int(did),discarded_correct_top_alt=int(missed and top),top_alt_wrong=int(missed and not top),hurt_with_opportunity=int(loss and could),hurt_no_improvement_exists=int(loss and not could),no_lever=int((delta==0).all()),request_changed=int(ch!=nom),selected_harm=int(loss),selected_tie=int(delta[ch]==0),natural_implied_abs=float(abs(adv[nom])),natural_implied_positive=int(adv[nom]>0),all_implied_nonpositive=int(adv.max()<=0),chosen_real_gain=int(delta[ch]))
      tag=k+('/top_alt_wrong' if missed and not top else '/correct_alt_left' if missed and top else '/hurt_no_opportunity' if loss and not could else '')
      if '/' in tag and tag not in ex:ex[tag]=dict(source=i,panel=panel,root=row['root'],natural=nom,issued=ch,ranked_alt=best,g=g,b=b,actual_bits=obs,true_adv=delta.tolist(),predicted_adv=adv.tolist())
  for k,v in o.items():O[k].update(v)
  save(dest/(str(i)+'.json'),o)
 for k,v in O.items():assert v['opportunity']==v['actual_help']+v['discarded_correct_top_alt']+v['top_alt_wrong']
 save(dest/'all.json',dict(metrics=O,examples=ex))
if __name__=='__main__':main()
