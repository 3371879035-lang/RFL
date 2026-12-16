from pathlib import Path
import os,sys
for x in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[x]='1'
P=Path(__file__).resolve().parent;S=P.parent/'sleep_lessons_v407';sys.path.insert(0,str(S));B=S/'prior_precision'/'feedback407b'
from portable408 import Policy
from secondary408 import issued,j,put
import numpy as np,hashlib,zipfile
def main():
 run=P/sys.argv[1];out=P/sys.argv[2];out.mkdir();n=0;w=0
 for i in j(run/'start.json')['sources']:
  models={}
  with np.load(run/'models'/str(i)/'policy_frozen.npz') as h:
   for k in 'UT':
    with np.load(B/f'{i}_{k}.npz') as b:ww={z:b[z] for z in ('warm','history','X','Y')}
    ww['P']=np.load(B/f'{i}_{k}_inverse.npy')
    for tag in ('full','end'):
     for a in ('read','route'):ww[tag+'_'+a]=h[k+'_'+tag+'_'+a+'_w']
     ww[tag+'_mean_branch_difference']=h[k+'_'+tag+'_dy']/max(1,h[k+'_'+tag+'_nr'])
    with (out/f'{i}_{k}.npz').open('xb') as f:np.savez_compressed(f,**ww)
    models[k]=Policy(out,i,k)
  for d in sorted((run/'capture'/str(i)).glob('*_blind')):
   ctx,old,qr=issued(d);cs=j(d/'cards.json')
   for k in 'UT':
    W=models[k].prepare(cs[k]);w+=1
    for r in j(d/(k+'_cases.json')):
     if 'q' not in r:continue
     o=r['opts'];qq=r['q'];h=r['h']
     for process,role in ((True,'adaptive'),(False,'end_only')):
      m=models[k].begin_failure(W,old[k,h],r['goal'],o,process);assert m.q==qq;a=m.after_diagnostic(r['o0']);assert a==r['plan'][role][0];b=m.after_first_whole(r['o1'][str(a)]);assert b==r['plan'][role][1]
      tag='full' if process else 'end';assert abs(m.repeat_minus_switch-r['alloc'][tag])<3e-10
      assert m.after_second_whole(r['o2'][str(b)])==r['keep'][role];n+=1
 put(out/'verified.json',dict(actual_held_failures=n//2,policies_per_failure=2,wave_tracks=w,new_rollouts=0))
 z=P/(out.name+'.zip')
 with zipfile.ZipFile(z,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as f:
  for p in sorted(out.iterdir()):f.write(p,p.name)
  for p in [P/'portable408.py',P/'decision408.py',S/'learner407.py',P/'USAGE.md',P/'PROTOCOL.md']:f.write(p,p.name)
 print(dict(bytes=z.stat().st_size,sha256=hashlib.sha256(z.read_bytes()).hexdigest(),verified=n))
if __name__=='__main__':main()

