"""Post-stop: trace the change of candidate composition in frozen T menus. No simulation."""
from audit505 import raw,read,sha,save
from pathlib import Path
from collections import Counter
out={}
for path in [Path('../complementary_preservation_rfl_v504'),Path('.')]:
    c=read(path/'RESULTS.json')['T']['coverage']
    d={v['root']:v for v in c['details']}
    summary={}
    for h in raw(path/'T.cover'):
        if 'first' not in h: continue
        def key(u):
            src,field,lo,hi,dst=u[0]
            return f'{src}/x{field}/{dst}'
        for label in {key(q) for q in h['first'][0]}|{'all'}:
            z=summary.setdefault(label,Counter())
            z['available']+=1
            if label not in ('all',key(h['a'])):continue
            z['chosen']+=1
            z['actual_divergence']+=int(h['receipt']['executed']!=h['o']['executed'])
            z['after_'+str(h['receipt']['bit'])]+=1
            if h['r'] in d:
                z['local']+=1
                for f in ['replica','oracle','cover','pick']:
                    z[f]+=int(d[h['r']][f]>0)
    out[path.resolve().name]=dict(sha=sha(path/'RESULTS.json'),groups=dict(sorted(summary.items())))
save('first_stage.json',out)
for k,v in out.items():print(k,{s:v['groups'].get(s) for s in ('all','3/x0/2','3/x2/2','3/x5/2')})
