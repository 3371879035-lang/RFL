"""Once-only load of V387 actual paid practice, not trial/held. Early prefix is taken from public historical records."""
from pathlib import Path
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import gzip,json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from channels388 import bank,yval
E=Path(__file__).resolve().parent;P=E.parent/'contested_probe_v387'/'run1'
def read(p):return json.loads(p.read_bytes())
def one(i):
    d=P/str(i);rows={k:[] for k in 'UT'};n=read(P/'train_end.json')['waves'];assert read(P/'exit.json')['complete']
    for j in range(n):
        b=d/f'{j:03}_practice'
        with np.load(b/'before.npz') as fr,np.load(b/'early.npz') as early,np.load(b/'t2_issued.npz') as s2,np.load(b/'predictions_before_outcomes.npz') as pre,np.load(b/'terminal.npz') as end,gzip.open(b/'routes.jsonl.gz','rt',encoding='utf8') as f:
            data={}
            for l,e,u,a,z,tr in map(json.loads,f):data[l,e,u,a]=(z,tr)
            for k in 'UT':
                t=k+'_';r=t+'inquire_';at=pre[t+'elig'];sel=pre[r+'sel'];op=pre[r+'aa'];li,si=np.where(op>=0);sl=sel[li];idx=at[sl];g=fr['goal'][idx];ids=fr['root'][idx];X=pre[t+'features'][sl];A=op[li,si];Y=end[r+'y'][li,si];req=s2[t+'req2'][idx];e=early[t+'e'][idx];o0=[];o1=[];z0=[];za=[];exe=[]
                for l,v,u,a in zip(idx,e,req,A):
                    ob,bt=data[l,v,u,-1];zz,tr=data[l,v,u,a];assert tr[:3]==bt[:3] and tr[3][:2]==bt[3][:2]
                    o0.append(bt[0][0]+[bt[0][1]]);o1.append(bt[1][0]+[bt[1][1]]);exe.append(bt[0][2]);z0.append(ob);za.append(zz)
                wild=bank(o0,o1,exe);now=bank(s2[t+'ob2'][idx],pre[t+'ob3'][idx],pre[t+'act'][idx]);np.testing.assert_array_equal(Y,yval(np.array(z0),np.array(za),g))
                rows[k].append((X,wild,now,A,g,Y,ids,np.full(len(Y),j,int),np.array(z0),np.array(za)))
    dst={}
    for k in 'UT':
        for col,ss in zip(('x','h','c','a','g','y','id','wave','z0','za'),zip(*rows[k])):dst[k+'_'+col]=np.concatenate(ss)
    with (E/'archive'/f'{i}.npz').open('xb') as f:np.savez_compressed(f,**dst)
    return i,{k:len(dst[k+'_y']) for k in 'UT'}
if __name__=='__main__':
    (E/'archive').mkdir()
    with ProcessPoolExecutor(max_workers=4) as ex:res=dict(ex.map(one,range(8)))
    (E/'archive'/'index.json').write_text(json.dumps({'source':str(P),'only':'81 native paid inquire practice waves; no old trial or held','rows':res},indent=2),encoding='utf8');print(res)
