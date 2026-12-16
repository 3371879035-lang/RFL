"""Same-history weight concentration, not another task or a confidence interval."""
import gzip
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
c=json.loads((HERE/'contract.json').read_text(encoding='utf-8'))
rows=[]
for seed in c['seeds']:
    sources=[]; actions=[]
    with gzip.open(HERE/'run1'/f'delayed_{seed}'/'shared_local.jsonl.gz','rt',encoding='utf-8') as f:
        for line in f:
            r=json.loads(line); e=r['event']; n=len(sources)
            if r['episode']>=96:
                ages=np.arange(n-1,-1,-1)
                g=np.exp(-ages/c['adaptation']['error_time_constant'])
                h=g*np.exp(-c['model']['distance_scale']*np.abs(np.array(sources)-e['source']).sum(1))*(np.array(actions)==e['action'])
                # Positive support was already observed in the stored review.
                assert h.sum()>0
                remainder=g-h
                b=h+c['shared_strength']/(c['shared_strength']+remainder.sum())*remainder
                local=h/h.sum(); shared=b/b.sum(); global_=g/g.sum()
                row=dict(seed=seed,episode=r['episode'],step=r['step'],
                    local_inverse_concentration=float(1/(local@local)),
                    shared_inverse_concentration=float(1/(shared@shared)),
                    global_inverse_concentration=float(1/(global_@global_)),
                    weight_squared_sum_ratio=float((shared@shared)/(local@local)))
                rows.append(row)
            sources.append(e['source']); actions.append(e['action'])
summary={str(step):{name:dict(mean=float(np.mean([r[name] for r in rows if r['step']==step])),
                             median=float(np.median([r[name] for r in rows if r['step']==step])))
                   for name in ('local_inverse_concentration','shared_inverse_concentration','global_inverse_concentration','weight_squared_sum_ratio')}
         for step in (0,1)}
result=dict(queries=len(rows),new_environment_calls=0,parameter_updates=0,summary=summary,queries_detail=rows,
    interpretation='Same realized shared-model history/query. Inverse sum of squared weights is a concentration index, not a count of independent observations. Only under independent equal-variance score noise would the squared-sum ratio be a variance ratio; no such empirical assumption is claimed.')
with (HERE/'run1/weight_geometry.json').open('x',encoding='utf-8',newline='\n') as f:
    json.dump(result,f,indent=2); f.write('\n')
print(json.dumps(summary,indent=2))
