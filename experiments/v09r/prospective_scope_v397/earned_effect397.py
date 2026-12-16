"""Stored prospective readout: gain of correctly bound feedback in predicting a *new* random late intervention, not knowing the value of the incumbent. No refits, no additional physics."""
from second_read397v2 import ROOT,K,Counter,js,u,plan,sep,phys
from pathlib import Path
import json,numpy as np,argparse
from collections import defaultdict
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');Wire=ap.parse_args().wire;r=ROOT/('second_wire2' if Wire else 'second2');assert js(r/'exit.json')['complete'];C=js(r/'start.json')['cfg'];out=r/'intervention_prediction';out.mkdir();agg=defaultdict(Counter);examples={}
 for i in C['sources']:
  st=defaultdict(Counter)
  for j in range(C['windows']):
   d=r/str(i)/f'{j:03}_practice';A=js(d/'new_questions_before_untried_action.json');D=js(d/'untried_source_results.json');S=js(d/'physically_observed_first_facts.json');W=js(d/'witness_outcomes_and_learning.json')['events'];ts=js(d/'first_experiments_and_common_witness_before_forks.json');me,tt,raw,ref=phys(d)
   for k in K:
    q=np.load(d/(k+'_before.npz'))
    for x,y,s,w,t in zip(A[k],D[k],S[k],W[k],ts[k]):
     if not x['proposed']:continue
     h,wt=t['h'],t['w'];g=int(q['g'][h]);tag=x['proposed']['random'];e,a=sep(tag);b0,v=x['b'],x['v'];other=b0 if e==v else v;B=s['B']['bit'];c=s['first'][plan(e,5)]['bit'];co=s['first'][plan(other,5)]['bit'];cW=w['actual'][plan(e,5)]['bit'];Bw=w['B']['bit'];os=raw[k,y['random']['id']];ow=raw[k,w['actual'][tag]['id']];true=u(B,os['y'],g)-u(B,c,g);dest=u(Bw,ow['y'],g)-u(Bw,cW,g);fo=x['before'][str(e)]
     cond=np.array(fo['conditional']);vD=cond[a]-cond[5];gd=vD[c,B];pb=np.array(fo['value'])[a]-fo['value'][5];sw=vD[co,B];assert np.isclose(pb,(np.array(fo['p'])[:,None]*np.array(fo['br'])*vD).sum(),atol=1e-6)
     pre_s=q['pre'][h,e,a]-q['pre'][h,e,5];pre_w=q['pre'][wt,e,a]-q['pre'][wt,e,5]
     exS=os['tr'][5][2] if os['steps']>5 else -3;exW=ow['tr'][5][2] if ow['steps']>5 else -3
     assert os['stage']==1 and ow['stage']==2
     row=dict(n=1,branch_diff=int(c!=co),nonzero=int(true!=0),need_better=int(true>0),true_sum=true,nonzero_w=int(dest!=0),source_positive_fails_at_witness=int(true>0 and dest<=0),witness_positive=int(dest>0),changed_direction=int(true*dest<0),ground_MSE=float((gd-true)**2),public_MSE=float((pb-true)**2),swapped_MSE=float((sw-true)**2),before_receipt_MSE=float((pre_s-true)**2),always_no_effect_MSE=float(true**2),ground_MAE=float(abs(gd-true)),public_MAE=float(abs(pb-true)),swapped_MAE=float(abs(sw-true)),ground_mean=float(gd),public_mean=float(pb),swapped_mean=float(sw),source_command_delivered=int(exS==a),witness_reached_late=int(exW!=-3),witness_command_delivered=int(exW==a),same_delivered=int(exS==exW),source_natural_was_chosen_at_witness=int(me[k,wt,e]['nat']==a),copied_source_MSE_at_witness=float((true-dest)**2),pre_witness_MSE=float((pre_w-dest)**2))
     for lab in ('all','branch_diff' if c!=co else 'branch_same','src_natural_failed' if not c&g else 'src_natural_met','same_final_bits_under_natural' if c==cW else 'different_final_bits_under_natural'):
      st[k+'/'+lab].update(row)
     if true*dest<0 and k not in examples:examples[k]=dict(source=i,wave=j,source_root=t['root'],unseen_root=t['prospective_root'],goal=g,program=tag,B_C_other=[B,c,co],ground=float(gd),public=float(pb),swap=float(sw),source_delta=true,unseen_delta=dest,late_delivered=[exS,exW])
    q.close()
  (out/(str(i)+'.json')).write_text(json.dumps(st,indent=2),encoding='utf8')
  for k,t in st.items():agg[k].update(t)
 (out/'all.json').write_text(json.dumps(dict(accumulated=agg,examples=examples,interpretation='Errors are sums, divide by n. All predictors issued before the uniformly chosen new source intervention. W observations are never used to choose it.'),indent=2),encoding='utf8')
if __name__=='__main__':main()
