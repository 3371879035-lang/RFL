"""Fixed 10/20/full-minute policy comparison. Capture practice prefixes before the first formal trial; no fit to a frozen task."""
from pathlib import Path
import sys,json,os,datetime,argparse
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[v]='1'
import numpy as np
from learn383 import Timing,commands,ROLES
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
E=Path(__file__).resolve().parent;root=E/'run1';out=E/'duration';js=lambda p:json.loads(p.read_bytes())
def dump(p,v):
    with p.open('x',encoding='utf8') as f:json.dump(v,f,indent=2)
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def capture(i):
    reg=js(out/'registration.json');cfg=js(root/'start.json')['cfg'];w=root/str(i);models={};d=out/str(i);d.mkdir();cuts=reg['wave_counts']
    for j in range(cuts[-1]):
        v=w/f'{j:03}_practice'
        with np.load(v/'t2_before_execution.npz') as q,np.load(v/'t3_after_receipt.npz') as l,np.load(v/'before_read.npz') as h,np.load(v/'terminal.npz') as z:
            sel=h['sel']
            for k in 'UT':
                t=k+'_';x=q[t+'x'];bb={n:q[t+n] for n in ('now','prior','gx')};qq={n:l[t+n] for n in ('receipt','zs','zr','vec','ex')};y=z[t+'y'];ac=l[t+'actual_receipt']
                if k not in models:models[k]=Timing(x.shape[1],cfg)
                used=models[k].add(x,bb,qq,ac,sel,y[sel,1:5],y[sel,5:9]);assert np.array_equal(used,z[t+'prospective_option_test'])
        if j+1 in cuts:np.savez_compressed(d/f'w{j+1}.npz',**{k+'_'+a:b for k,m in models.items() for a,b in m.snapshot().items()})
    return i
def measure(i):
    cfg=js(root/'start.json')['cfg'];cuts=js(out/'registration.json')['wave_counts'];w=root/str(i);co=defaultdict(Counter);mods={}
    for lab,path in [('10',out/str(i)/f'w{cuts[0]}.npz'),('20',out/str(i)/f'w{cuts[1]}.npz'),('full',w/'frozen383.npz')]:
        with np.load(path) as f:
            for k in 'UT':
                t=k+'_';m=Timing(f[t+'wn'].shape[0],cfg)
                for a in m.snapshot():setattr(m,a,f[t+a])
                mods[k,lab]=m
    for j in range(cfg['blind_panels']):
        d=w/f'{j:03}_blind'
        with np.load(d/'t2_before_execution.npz') as p,np.load(d/'t3_after_receipt.npz') as l,np.load(d/'terminal.npz') as z:
            for k in 'UT':
                t=k+'_';x=p[t+'x'];base=p[t+'base_submit'];obs=l[t+'reached'];live=l[t+'live'];act=l[t+'actual_receipt'];y=z[t+'y'];ii=np.arange(len(y));rr={}
                for lab in ('10','20','full'):
                    m=mods[k,lab];b=m.begin(x,base);q=m.arrived(x,b,obs,live,act);a=commands(b,q);rr[lab]=a
                    for role in ROLES:
                        v=y[ii,a[role]];co[t+lab+'_'+role].update(n=len(v),positive=int((v>0).sum()),negative=int((v<0).sum()),net=int(v.sum()))
                        if lab=='full':assert np.array_equal(a[role],l[t+role+'_cmd'])
                for lab in ('10','20'):
                    for role in ROLES:
                        gap=y[ii,rr['full'][role]]-y[ii,rr[lab][role]];co[t+'full_minus_'+lab+'_'+role].update(net=int(gap.sum()),better=int((gap>0).sum()),worse=int((gap<0).sum()),different_program=int((rr['full'][role]!=rr[lab][role]).sum()))
    return dict(source=i,counts=co)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=('capture','measure'));a=ap.parse_args();cfg=js(root/'start.json')['cfg']
    if a.mode=='capture':
        waves=[json.loads(s) for s in (root/'waves.jsonl').read_text().splitlines() if s.strip()];assert waves[-1]['seconds']>1200 and not (root/'train_end.json').exists()
        cuts=[max((w for w in waves if w['seconds']<=b),key=lambda w:w['waves']) for b in (600,1200)];out.mkdir()
        dump(out/'registration.json',dict(utc=now(),budgets=[600,1200],wave_counts=[v['waves'] for v in cuts],elapsed=[v['seconds'] for v in cuts],practice_opened=[v['physical']['opened'] for v in cuts],any_trial_exists=any(root.glob('[0-7]/000_trial')),design='These two fully finished training prefixes vs the prescribed final frozen whole run. No additional training episodes and no selection/replacement of deployed policies. Read all three on identical fresh measured routes.'))
        with ProcessPoolExecutor(max_workers=4) as pp:assert list(pp.map(capture,cfg['sources']))==cfg['sources']
        dump(out/'captured.json',dict(utc=now(),before_formal_trial=not any(root.glob('[0-7]/000_trial'))))
    else:
        assert js(root/'exit.json')['complete'];c=defaultdict(Counter)
        with ProcessPoolExecutor(max_workers=4) as pp:
            for s in pp.map(measure,cfg['sources']):
                dump(out/str(s['source'])/'held.json',s)
                for a,v in s['counts'].items():c[a].update(v)
        dump(out/'held_summary.json',dict(tested_on='identical V383 frozen roots; every chosen path was actually completed; earlier checkpoints are readouts, not admitted actors',counts=c))
if __name__=='__main__':main()
