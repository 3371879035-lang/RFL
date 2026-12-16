"""Read only stored paid and future receipts; never starts an environment."""
from practice450 import *
from arena449 import unpack
import argparse, json

def one(directory,z):
    win,i=z['win'],z['i']
    raw=directory/f'raw_{win}_{i}.jsonl.gz';data=directory/z['name']
    assert dig(raw)==z['raw'] and dig(data)==z['data']
    got=[];stats=Counter()
    with gzip.open(raw,'rt',encoding='utf8') as f:
        alive=False
        for line in f:
            op,x=json.loads(line)
            if op=='source' and isinstance(x,dict):src=x
            elif op=='public':
                b,F,_,_,legal=x;alive=True;pairs={};pending={};seals=set();future=[];teach=0
            elif not alive:continue
            elif op=='receipt':
                t,p,native=x;ref,ctrl=unpack(native);assert set(ctrl)=={F,p} and F!=p and legal[p]
                assert (t,p) not in pairs
                pairs[t,p]=dy(ref,ctrl,src['g'],F,p),price(ref,ctrl,F,p)
                stats['priced_pairs']+=1
            elif op=='ask':
                name,t,p,route,cf,n=x
                assert t in (100,101) and cf>=0 and route=='full' and legal[p] and F!=p
                pending[name,t,p]=(route,cf)
            elif op=='read':
                name,t,p,d,_,fee,a,unread=x
                del pending[name,t,p];assert pairs[t,p]==(d,fee)
                stats['reads']+=1
            elif op=='seal':
                name,n,a,cf,c,ds=x;assert not pending
                if ds:
                    assert n!=F and len(ds)<=4
                    checked=[pairs[130+j,n] for j in range(len(ds))]
                    assert [u for u,_ in checked]==ds and cf+sum(v for _,v in checked)==c
                else:assert c==cf and n==F
                assert c<=BUD and a==(n if sum(ds)>0 else F)
                seals.add((n,a,c));stats['whole_seals']+=1
            elif op=='apply':
                t,p=x; assert t==270+len(future) and seals
                ref,ctrl=unpack(p);future.append({a:dy(ref,ctrl,src['g'],F,a) for a in ctrl})
            elif op=='teach':
                dep,actions,standard,forks,base,values=x;assert dep==teach and len(future) in (8,16)
                teach+=1;costed=lambda o: (1-o[2]/BUD)*np.mean([r[o[1]] for r in future])
                assert tuple(standard[:3]) in seals and all(tuple(o[:3]) in seals for o in forks)
                s=np.float32(costed(standard));q=np.asarray([costed(o) for o in forks],'f4')
                assert abs(s-base)<1e-7;np.testing.assert_allclose(q,values,rtol=0,atol=1e-7)
                got.extend((src['root'],b,dep,a,float(t)) for a,t in zip(actions,q-s))
            elif op=='end_case':
                assert teach==2; stats['physical_fork_cases']+=1;alive=False
    with np.load(data,allow_pickle=False) as d:
        if got:
            np.testing.assert_array_equal(np.array(got)[:,:4],np.stack([d[k] for k in ('rt','b','dep','q')],-1))
            np.testing.assert_array_equal(np.array(got)[:,4],d['y'])
            assert np.isfinite(d['x']).all()
            stats['labels']=len(got);stats['positive']=int((d['y']>0).sum());stats['negative']=int((d['y']<0).sum())
        else:assert not d.files
    assert stats['labels']==z['counts'].get('label_pairs',0)
    return stats

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('wave',type=Path);a=p.parse_args()
    z=rd(a.wave/'wave.json');res=sum((one(a.wave,x) for x in z['shards']),Counter())
    out=dict(checked_wave=str(a.wave.resolve()),shards=len(z['shards']),counts=dict(res),beyond='not a performance estimate')
    wr(a.wave/'readback.json',out);print(enc(out))
