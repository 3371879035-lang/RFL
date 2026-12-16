from program_raw398 import *
from policy398 import FeedbackProgram
from concurrent.futures import ProcessPoolExecutor
import argparse
def process(a):
 i,r,C,out=a;d0=r/str(i);dest=out/str(i);dest.mkdir();ds=[]
 for k in K:
  rows=[];qx=[];qy=[];qcheck=[];p=dest/k;p.mkdir()
  for j in range(C['cal']+C['study']):
   d=d0/f'{j:03}_practice';inf=dict(np.load(d/(k+'_original_early.npz')));root,b,g=[inf[v] for v in ['root','b','g']]
   if j<C['cal']:
    rs=J(d/'ordinary_randomized_programs.json')[k];trip=[(u['h'],u['x'],u) for u in rs]
   else:
    nm=J(d/'third_actual_receipt_and_submissions.json')[k];gr=J(d/'complete_third_grading_and_label.json')[k];qq=J(d/'new_literal_before_purchase.json')[k];sl=J(d/'paired_slate_before_any_outcomes.json')[k]['tickets'];trip=[(o['t'],o['x'],y) for o,y in zip(nm,gr)]
    for q,y,tk in zip(qq,gr,sl):
     if q['indices']:
      assert q['old_labels']==len(qcheck)
      qx.append(q['x'][q['indices']['value']]);qy.append(y['gain'])
    qcheck=list(qy)
   for h,x,rec in trip:
    acts=rec['actual'];B=rec['B']['bit'];c=getv(acts,4)['bit'];dy=[U(B,getv(acts,n)['bit'],int(g[h]))-U(B,c,int(g[h])) for n in range(5)];rows.append((root[h],b[h],g[h],x,dy))
  assert len({int(row[0]) for row in rows})==len(rows);saved=J(d0/'tested_library_before_trial.json')[k];chosen=J(d0/'whole_selection_before_blind.json')[k];roots,bs,gs,xs,ys=map(np.asarray,zip(*rows));np.savez_compressed(p/'memory.npz',roots=roots,b=bs,g=gs,x=xs.astype('f'),y=ys);mu,sd,w,av=regr(qx,qy) if qy else (np.array([]),np.array([]),np.array([]),0.);np.savez_compressed(p/'question.npz',x=np.asarray(qx),y=np.asarray(qy),mu=mu,sd=sd,w=w,average=av);store(p/'programs.json',dict(tested=saved,chosen=chosen,code4='defer to actual local default'))
  policy=FeedbackProgram(p);tested=0;over=Counter()
  for j in range(C['blind']):
   d=d0/f'{j:03}_blind';inf=dict(np.load(d/(k+'_original_early.npz')));issued=J(d/'after_receipt_issued_before_any_trial_end.json')[k]
   for h,t in enumerate(issued):
    cmds=t['commands']
    for method in ('selected','value_library','ground_library','random_library','before_library','conditional_library'):
     a=policy.late(inf['b'][h],inf['g'][h],t['actual_receipt_x'],cmds['old_r'],cmds['neural'],method);assert a==cmds[method]
     over[method]+=int(a!=4);tested+=1
  ds.append(dict(arm=k,trained_questions=len(qy),stored_experiences=len(rows),old_tested=sum(len(v) for v in saved.values()),matched_blind_commands=tested,nondefault_symbols=over))
 return i,ds
def main():
 p=argparse.ArgumentParser();p.add_argument('--run',required=True);r=P/p.parse_args().run;C=J(r/'start.json')['cfg'];assert J(r/'exit.json')['complete'];o=r/'portable';o.mkdir()
 with ProcessPoolExecutor(max_workers=min(3,len(C['sources']))) as pool:rows=dict(pool.map(process,[(i,r,C,o) for i in C['sources']]))
 store(o/'inventory.json',rows);print('packed sources:',len(rows))
if __name__=='__main__':main()

