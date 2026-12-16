"""Post-hoc explanation, no policy adoption: use J's ranking but G's original amount of change within each stratum."""
from analyze363 import *
def measure(i):
    s=defaultdict(Counter)
    with gzip.open(EV/f'{i}.jsonl.gz','rt',encoding='utf8') as f:
        for ln in f:
            if not ln.startswith('{"ev":"panel_seal","ph":"blind"'):continue
            seal=json.loads(ln);b=seal['bout'];rows=rd(EV/f'{i}_{b}_blind_inputs.npz');truth=rd(REP/f'{i}_{b}_blind_truth.npz')
            assert rows['root'].tolist()==seal['ids']==truth['root'].tolist()
            a=rows['orig'];y=truth['y'];rows0=rows['ok'];gs={}
            for j in seal['perm']:
                if rows0[j]:gs.setdefault((int(rows['co'][j]),int(rows['goal'][j]),bool(a[j])),[]).append(j)
            for k in I:
                g=a^np.asarray(seal['send'][k+'G']);nt=len(g)
                for method in ('G','C','D','J','S','O'):
                    score=seal['score']['O' if method=='O' else k+method]
                    use=np.zeros(nt,bool)
                    for gg in gs.values():
                        count=int(g[gg].sum());jj=sorted(gg,key=score.__getitem__,reverse=True)
                        use[jj[:count]]=True
                    assert int(use.sum())==int(g.sum())
                    if method=='G':assert np.array_equal(use,g)
                    val=(use.astype(int)-g.astype(int))*y
                    prev=np.where(a^g,truth['z1'],truth['z0']);next0=np.where(a^use,truth['z1'],truth['z0'])
                    s[k+method].update(bouts=1,flips=int(use.sum()),net_vs_Z=int((use*y).sum()),net_vs_G=int(val.sum()),actions_different=int((use!=g).sum()),
                        better_vs_G=int((val>0).sum()),worse_vs_G=int((val<0).sum()),both_vs_G=int((next0==3).sum()-(prev==3).sum()))
    return s
def main():
    q=defaultdict(Counter)
    with ProcessPoolExecutor(max_workers=4) as p:rows=list(p.map(measure,C['sources']))
    for r in rows:
        for k,v in r.items():q[k].update(v)
    official=read(E/'results.json')['pooled']['policy']
    for k,v in q.items():
        assert v['bouts']==64 and v['flips']==official['blind/all/'+k[0]+'G']['flip'] and v['net_vs_Z']-v['net_vs_G']==official['blind/all/'+k[0]+'G']['net']
    assert q and all(k in q for k in ('UG','UJ','TG','TJ'))
    with (E/'reverse_quota.json').open('x',encoding='utf8') as f:json.dump(dict(post_hoc=True,selection_allowed=False,shared_measured_alternatives=True,pooled=q,by_source=rows),f,indent=2)
    print('posthoc',q['UJ'],q['TJ'])
if __name__=='__main__':main()
