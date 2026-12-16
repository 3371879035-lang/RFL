from policy389 import PublicPolicy,E
from pathlib import Path
import json,gzip,argparse
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import numpy as np
def read(p):return json.loads(p.read_bytes())
def one(task):
    r,i,cfg=task;co=Counter();pol={k:PublicPolicy(r,i,k) for k in ('U','T')};a=read(r/str(i)/'adopt.json');roles=cfg['roles']
    for j in range(cfg['blind_panels']):
        d=r/str(i)/f'{j:03}_blind';fr=np.load(d/'issued.npz')
        with gzip.open(d/'actual_routes.jsonl.gz','rt',encoding='utf8') as f:pool={tuple(ky):(tr,rc) for ky,_,tr,rc in map(json.loads,f) if ky[-1]==-1 and ky[1]==-1}
        for k in pol:
            t=k+'_';pairs=[pool[tuple(ky)+(-1,)] for ky in fr[t+'ky']];obs=[[w[0]+[w[1]] for w in tr[:4]] for tr,rc in pairs];q=[[x[1] for x in rc[:3]] for tr,rc in pairs];e=[[x[2] for x in rc[:3]] for tr,rc in pairs]
            g=fr[t+'goal'];avail=np.ones(len(g),bool);inc=np.full(len(g),-1,int)
            for n in [*roles,'selected']:
                out=pol[k].third(g,obs,q,e,inc,avail,n);u=('checked_linked' if a[k] else 'current') if n=='selected' else n
                assert np.array_equal(out,fr[t+'a_'+u]);co['decision_checks']+=len(g)
            co['public_inputs']+=len(g)
        fr.close()
    return co
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');q=ap.parse_args();r=E/('wire1' if q.wire else 'run1');assert read(r/'exit.json')['complete'];p=r/'public_api_checked.json';cfg=read(r/'start.json')['cfg']
    with ProcessPoolExecutor(max_workers=min(3,len(cfg['sources']))) as ex:res=sum(ex.map(one,[(r,i,cfg) for i in cfg['sources']]),Counter())
    with p.open('x',encoding='utf8') as f:json.dump(dict(agreed=True,**res),f,indent=2)
if __name__=='__main__':main()
