from pathlib import Path
import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[n]='1'
import json,numpy as np
from concurrent.futures import ProcessPoolExecutor
E=Path(__file__).resolve().parent;P9=E.parent/'practice_revises_explanation_v389';P=P9/'run1';D=E/'memory';K=('U','T')
def js(p):return json.loads(p.read_bytes())
def worker(i):
    out={};rows={k:[] for k in K};count=0
    for j in range(js(P/'train_end.json')['waves']):
        f=P/str(i)/f'{j:03}_practice';h=js(f/'hypothesis_predictions.json');fb=js(f/'quad_feedback.json')
        with np.load(f/'issued.npz') as data:x={k:data[k+'_t'] for k in K}
        for z,v in zip(h,fb,strict=True):
            assert z['k']==v['k'] and z['root']==v['root']
            if not z['reached']:continue
            k=z['k'];b0,r0=v['raw'][0];b1,r1=v['raw'][1];rows[k].append((z['root'],z['g'],z['a'],x[k][z['i']],z['t1'],b0,r0,b1,r1))
    for k in K:
        q=rows[k];count+=len(q)
        for name,arr in zip(('id','g','a','x0','x1','b0','r0','b1','r1'),zip(*q)):out[k+'_'+name]=np.asarray(arr,np.int64 if name=='id' else np.int16)
        assert len(np.unique(out[k+'_id']))==len(q)
    with (D/f'{i}.npz').open('xb') as f:np.savez_compressed(f,**out)
    return count
if __name__=='__main__':
    D.mkdir();assert js(P/'exit.json')['complete']
    with ProcessPoolExecutor(max_workers=4) as ex:cs=list(ex.map(worker,range(8)))
    (D/'summary.json').write_text(json.dumps(dict(ticket_counts=cs,phase='only V389 practice'),indent=2),encoding='utf8')
