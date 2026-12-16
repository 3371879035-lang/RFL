"""Nested exact-input collision check on frozen blind: do the two original public observations disambiguate the head?
No refitting. Excludes task IDs, geography assignments, internal seeds, future observations and terminal bits from keys.
"""
from arena370 import *
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
O=R/'report'
def freeze(x):return tuple(map(freeze,x)) if isinstance(x,list) else x
def one(i):
    b=read(R/'exit.json')['waves'];z=rd(R/f'{i}_{b}_blind_frame.npz');ix=np.flatnonzero(z['ok']);loc={int(z['root'][j]):ii for ii,j in enumerate(ix)}
    end=np.full((len(ix),2),-1,int);public=[]
    with gzip.open(R/f'{i}_{b}_final.jsonl.gz','rt',encoding='utf8') as f:
        for line in f:
            r=json.loads(line);ev=r['ev']
            if ev=='open':look={rid:j for j,rid in enumerate(r['ids'])};op=r['op']
            elif ev=='arrive':arr=r['obs']
            elif ev=='pre':
                public=[(freeze(op[look[int(z['root'][j])]]),freeze(arr[look[int(z['root'][j])]]),int(r['offer'][j])) for j in ix]
            elif ev=='path' and r['r'] in loc:end[loc[r['r']],int(r['slot'] is not None)]=r['z']
    assert (end>=0).all();G=defaultdict(list);S=defaultdict(list)
    for n,j in enumerate(ix):
        rid=int(z['root'][j]);orig=int(z['orig'][j]);go=int(z['goal'][j]);u=B.utility(end[n,0],end[n,1],go)
        k=(z['h'][j].tobytes(),z['l'][j].tobytes(),orig,go)
        val=(int(u),rid,int(end[n,0]),int(end[n,1]),n)
        G[k].append(val);S[(k,public[n])].append(val)
    def stats(table):
        counts=[Counter(row[0] for row in v) for v in table.values()]
        return dict(patterns=len(table),contradictory=sum(bool(c[1] and c[-1]) for c in counts),floor=sum(min(c[1],c[-1]) for c in counts))
    witness=None
    for (k,pp),rows in S.items():
        plus=next((r for r in rows if r[0]==1),None);minus=next((r for r in rows if r[0]==-1),None)
        if plus and minus:
            witness=dict(source=i,goal=k[-1],orig=k[-2],step0=pp[0],step1=pp[1],offer=pp[2],same_public_request_better=plus[:4],same_public_request_worse=minus[:4]);break
    return stats(G),stats(S),witness
def main():
    with ProcessPoolExecutor(max_workers=8) as ex:outs=list(ex.map(one,C['sources']))
    res={lab:{k:sum(o[j][k] for o in outs) for k in outs[0][j]} for j,lab in enumerate(('head','head_and_observations'))}
    res['first_witness']=next((a[2] for a in outs if a[2] is not None),None);save(O/'available_evidence.json',res)
if __name__=='__main__':main()
