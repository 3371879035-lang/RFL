"""What produced the checked policy's net difference? Which first-epoch single-receipt shadows changed a predicate?"""
from pathlib import Path
from collections import Counter,defaultdict
import json
import numpy as np
E=Path(__file__).resolve().parent;r=E/'run1';read=lambda p:json.loads(p.read_bytes())
def main():
    cfg=read(r/'start.json')['cfg'];out=defaultdict(Counter);counts=defaultdict(Counter);ex=[];per={}
    for i in cfg['sources']:
        d=r/str(i);credit=E/'credit1'/str(i);case=read(credit/'credit_models.json')
        for k,v in case.items():
            if v is None:continue
            counts[k]['available']+=1;counts[k]['changed_terms']+=int(set(map(tuple,v['full']['terms']))!=set(map(tuple,v['without_contrast']['terms'])))
        for j in range(cfg['refit'],2*cfg['refit']):
            issued=read(credit/f'{j:03}_requests.json');actual=read(credit/f'{j:03}_consequences.json')
            for a,z in zip(issued,actual):
                if z['y'][0]==z['y'][1]:continue
                k=a['k'];v=case[k];ex.append(dict(source=i,k=k,past=dict(root=v['root'],late=v['a'],y=v['y'],raw=v['raw'],side=v['old_sides']),later=dict(root=a['ky'][0],goal=a['g'],actual=a['original'],without=a['no_contrast'],bits=z['raw'],y=z['y'])))
        ss=defaultdict(Counter)
        for j in range(cfg['blind_panels']):
            b=d/f'{j:03}_blind'
            with np.load(b/'issued.npz') as p,np.load(b/'action_feedback.npz') as f:
                for k in ('U','T'):
                    a=p[k+'_a_checked_linked'];c=p[k+'_a_current'];delta=f[k+'_checked_linked_y']-f[k+'_current_y']
                    for tag,mask in [('add',(a>=0)&(c<0)),('withdraw',(a<0)&(c>=0)),('substitute',(a>=0)&(c>=0)&(a!=c))]:
                        z=delta[mask];co=ss[k+':'+tag];co.update(n=len(z),better=int((z>0).sum()),worse=int((z<0).sum()),net=int(z.sum()))
        for k,v in ss.items():out[k].update(v)
        per[i]=ss
    with (r/'report'/'decision_paths.json').open('x',encoding='utf8') as f:json.dump(dict(all=out,by_source=per,credit_scope=counts,nonneutral_next_decisions=ex),f,indent=2)
if __name__=='__main__':main()
