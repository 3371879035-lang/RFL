from pathlib import Path
from read398 import J,P,K,target,store
from trust398 import *
import time,datetime,hashlib,json,argparse
from concurrent.futures import ProcessPoolExecutor
def slot(p,k):
 load=lambda n:J(p/(n+'.json'))
 opts=load('source_and_reserved_recipient')[k];asks=load('investigations_before_witness')[k];w=load('witness_facts')[k];don=load('source_facts')[k];rr=load('hypotheses_before_recipient');pp=load('third_predictions_and_issued_programs')['pred'][k];zf=dict(np.load(p/(k+'_public_model.npz')));rows=[]
 for o,a,z,s,m,cc,pre in zip(opts,asks,w,don,rr['main'][k],rr['comparisons'][k],pp):
  h,v,t=o['h'],o['v'],o['target'];wh=a['chosen']['usefulness'];bs=zf['base'][h,v];bw=zf['base'][wh,v];ys=target(s);yw=target(z['usefulness']);q={n:np.array(pre[n]) for n in ['base','source','usefulness','geometry','swapped']}
  q.update(es=ys-bs,ew=yw-bw,sw_s=yw-bs,sw_w=ys-bw,xs=zf['x'][h,v],xw=zf['x'][wh,v],xt=zf['x'][t,v],rules={'usefulness':m['usefulness'],**{n:cc[n] for n in ['geometry','source','swapped']}},h=t,g=int(zf['g'][t]),root=int(zf['root'][t]),b=int(zf['b'][t]),v=int(v));rows.append(q)
 return rows
def source(args):
 i,A,out,C=args;home=A/str(i);dest=out/str(i);dest.mkdir();models={}
 for k in K:
  old=[]
  for wi in range(C['training_until']+1):
   if wi%8==7:continue
   d=home/f'{wi:03}_practice';inp=slot(d,k);aa=J(d/'third_measured_and_next_learning.json')[k]['actual'];assert len(inp)==len(aa)
   for q,z in zip(inp,aa):assert q['root']==z['root'];old.append((q,target(z)))
  assert len(set(q['root'] for q,y in old))==len(old)
  models[k]=train(old);store(dest/(k+'_frozen_trust.json'),dict(source=i,arm=k,training_roots=[q['root'] for q,y in old],models=models[k],time=datetime.datetime.now().isoformat()))
 wi=C['validation_from'];counts={k:0 for k in K};ahead=0
 while True:
  if wi%8==7:wi+=1;continue
  d=home/f'{wi:03}_practice';ready=d/'third_predictions_and_issued_programs.json'
  # The following downstream file is produced after parent nominations and implies that the JSON above is closed.
  if not (d/'third_executions.json').is_file():
   if (A/'practice_end.json').is_file() and wi>=J(A/'practice_end.json')['waves']:break
   if (A/'exit.json').is_file() and not J(A/'exit.json')['complete']:raise RuntimeError('parent incomplete')
   time.sleep(.65);continue
  rec={}
  for k in K:
   rr=[]
   for q in slot(d,k):
    preds,la=act_all(q,models[k]);cmd={n:int(np.argmax(np.r_[0,p[:3]])) for n,p in preds.items()};rr.append(dict(root=q['root'],h=q['h'],b=q['b'],v=q['v'],g=q['g'],cmd=cmd,pred={n:x.tolist() for n,x in preds.items()},weights=la));counts[k]+=1
   rec[k]=rr
  wrote_before_full=not (d/'third_measured_and_next_learning.json').exists();ahead+=int(wrote_before_full)
  store(dest/f'{wi:03}_committed.json',dict(wave=wi,outcomes_opened=False,parent_grade_absent_at_write_start=wrote_before_full,cases=rec));wi+=1
 store(dest/'end.json',dict(counts=counts,grade_absent_windows=ahead));return i
def main():
 c=J(P/'trust_contract.json');assert J(P/'run1/start.json')['cfg']['cycle']==8
 r=P/'trust1';r.mkdir();carry=[int(f.name.split('_')[0]) for f in (P/'run1').glob('*/[0-9]*_practice')];store(r/'start.json',dict(time=datetime.datetime.now().isoformat(),max_parent_dir_when_started=max(carry),cfg=c,inputs={n:hashlib.sha256((P/n).read_bytes()).hexdigest() for n in ['trust398.py','run_trust398.py','trust_contract.json']}))
 with ProcessPoolExecutor(max_workers=8) as p:
  for i in p.map(source,[(i,P/'run1',r,c) for i in c['sources']]):print('done',i,flush=True)
 store(r/'exit.json',dict(complete=True))
if __name__=='__main__':main()

