"""Finite held-panel diagnostic only: what cannot be separated by the actual opening interface?"""
from collections import defaultdict,Counter
from analysis344 import E,R,rd,save,stream,stats
def run(i):
    openings={};out=defaultdict(dict);bucket=defaultdict(list);counts=Counter();examples={}
    for q in stream(R/f'{i}.jsonl.gz'):
        if q['ev']=='held_opening':
            r=q['r'];x,k=q['pub'];openings[r]=(tuple(x),k);bucket[openings[r]].append(r)
        if q['ev']=='path' and q['phase']=='held':out[q['r']][q['rc']['b']]=q['z']
    for (x,k),rr in bucket.items():
        opts=[(None,0)]+[(b,g) for b in range(4) if b!=k for g in (1,2)]
        def utility(r,b,g):
            v=stats(out[r][None],out[r][b],g);return v['rescue']-v['harm']
        scores=[sum(utility(r,b,g) for r in rr) for b,g in opts]
        individual=sum(max(utility(r,b,g) for b,g in opts) for r in rr);cap=max(scores)
        assert 0<=cap<=individual
        counts.update(contexts=1,roots=len(rr),separate_oracle=individual,same_opening_oracle=cap)
        if len(rr)>1:
            counts.update(repeated_contexts=1,repeated_roots=len(rr),repeated_oracle=individual,repeated_bound=cap,conflicted_contexts=individual>cap)
            if individual>cap and not examples:examples=dict(i=i,public=[x,k],members=rr,z_and_actions={r:{'B' if b is None else str(b):v for b,v in out[r].items()} for r in rr},separate=individual,opening=cap)
    return dict(i=i,counts=counts,example=examples)
def main():
    assert rd(R/'exit.json')['complete'];ss=[run(i) for i in range(8)];tot=sum((s['counts'] for s in ss),Counter())
    save(E/'opening_bounds.json',dict(counts=tot,sources=ss,scope='retrospective upper bounds on these tasks only, not a learned policy or population ceiling'));print('fixed-panel bounds',dict(tot))
if __name__=='__main__':main()

