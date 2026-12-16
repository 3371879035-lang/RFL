"""Post-run descriptive diagnostic. Use measured pairs to inspect the shrinkage pressure; not a policy search."""
import gzip
import json
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
E=Path(__file__).resolve().parent;R=E/'run1'
C=json.loads((E/'contract.json').read_text(encoding='utf8'))
def effect(b,a,g):
    return -1 if b & ~a else int(bool((a & ~b) & g))
def add(stats,k,y,pre,change):
    for name in ('all',str(k)):
        d=stats[name]; d.update(n=len(y),den=float(change@change),num=float(change@(y-pre)),
            base_err=float((y-pre)@(y-pre)),delta_abs=float(abs(change).sum()))
def summarize(stats):
    out={}
    for k,v in stats.items():
        a=v['den'];b=v['num'];n=v['n']
        out[k]=dict(n=n,A=a,B=b,unconstrained_constant=b/a,optimal_nonnegative_constant=max(0,b/a),
            mean_abs_broad_delta=v['delta_abs']/n,base_mse=v['base_err']/n,full_minus_base_mse=(a-2*b)/n)
    return out
def main():
    results=json.loads((E/'results.json').read_text(encoding='utf8'))
    archive=defaultdict(Counter);blind=defaultdict(Counter);sf=[]
    for i in C['sources']:
        ah=defaultdict(Counter);bb=defaultdict(Counter)
        with np.load(R/f'{i}_archive.npz') as f:
            for j in range(48):
                pre=f[f'{j}_pre'];y=f[f'{j}_y'].astype('d');change=f[f'{j}_b']@f[f'{j}_e']
                for t in (archive,ah):add(t,'historical_warm' if j%2 else 're_read_cold',y,pre,change)
        ph=None
        with gzip.open(R/f'{i}.jsonl.gz','rt',encoding='utf8') as f:
            for l in f:
                r=json.loads(l);ev=r['ev']
                if ev=='open':
                    ph=r['ph']
                    if ph=='blind':goal=dict(zip(r['ids'],r['goal']))
                elif ph=='blind':
                    if ev=='app_seal':
                        idx={rid:j for j,rid in enumerate(r['ids'])};off=r['offer'];anchor=r['anchor']
                        pre=np.asarray(r['margins']['Z']);change=np.asarray(r['margins']['G'])-pre
                        y=np.full(len(pre),np.nan);base={}
                    elif ev=='path' and r['r'] in idx:
                        rid=r['r'];j=idx[rid]
                        if r['slot'] is None:base[rid]=r['z']
                        elif r['slot']==[1,off[j]]:y[j]=effect(base[rid],r['z'],goal[rid])
                    elif ev=='panel_end':
                        assert np.isfinite(y).all()
                        for t in (blind,bb):add(t,anchor,y,pre,change)
        sf.append(dict(i=i,archive=summarize(ah),blind=summarize(bb)))
    blind=summarize(blind);archive=summarize(archive)
    z=results['pooled']['policies']['blind/all/Z'];g=results['pooled']['policies']['blind/all/G']
    assert blind['all']['n']==z['eligible'] and archive['all']['n']==results['archive']['unique_targets']
    assert abs(blind['all']['full_minus_base_mse']-(g['squared_error_sum']-z['squared_error_sum'])/z['eligible'])<1e-10
    out=dict(purpose='Retrospective read-only diagnosis, never used to fit, select or re-evaluate a policy.',
        meaning='MSE(c)-MSE(0)=(A*c*c-2*B*c)/n for scaling the OLD broad correction. It says nothing about all possible context-specific hypotheses.',
        archive=archive,blind=blind,sources=sf)
    with (E/'diagnosis.json').open('x',encoding='utf8') as f:json.dump(out,f,indent=2,allow_nan=False)
    print(json.dumps(dict(archive=archive,blind=blind),indent=1))
if __name__=='__main__':main()
