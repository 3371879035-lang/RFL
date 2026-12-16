"""Independent read of pretrial forecasts, native receipts and independent future applications (no new episodes)."""
from pathlib import Path
import sys,hashlib,json,gzip,argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
HERE=Path(__file__).resolve().parent;V449=HERE.parent/'action_practice_v449';sys.path.insert(0,str(V449))
from arena449 import unpack,dy,price,process
def rd(p):return json.loads(p.read_bytes())
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for d in iter(lambda:f.read(2**20),b''):h.update(d)
    return h.hexdigest()
def signature(vec,bank):
    if not np.any(vec[:3]!=0):return 0
    x=(vec.astype('f4')-bank['mz'])/bank['sz'];C=bank['zc'];return int(np.argmin(np.maximum(0,(x*x).sum()+(C*C).sum(1)-2*x@C.T)))+1
def states(raw):
    src=None;r=None
    with gzip.open(raw,'rt',encoding='utf8') as f:
        for line in f:
            nm,v=json.loads(line)
            if nm=='source452':src=v
            elif nm=='case452':
                assert r is None;r=dict(key=v,src=src,receipts={},confirm=[],future=[])
            elif r is not None:
                if nm=='receipt':
                    t,a,pack=v;assert t in (100,101) and (t,a) not in r['receipts']
                    assert (t==101)==('pre' in r) and not r['confirm']
                    r['receipts'][t,a]=pack
                elif nm=='public452':
                    r['pub']=v;assert len(r['receipts'])==1 and 'pre' not in r
                elif nm=='pre452':
                    assert 'pub' in r and 'pre' not in r and all(t==100 for t,a in r['receipts'])
                    r['pre']=v
                elif nm=='nominations452':
                    assert 'pre' in r and not r['confirm'];r['arms']=v
                elif nm=='confirm452':
                    t,pack=v;assert t==130+len(r['confirm']) and 'pre' in r and not r['future'];r['confirm'].append(pack)
                elif nm=='sealed452':
                    assert len(r['confirm'])==4 and not r['future'];r['seal']=v
                elif nm=='future452':
                    t,pack=v;assert t==270+len(r['future']) and 'seal' in r;r['future'].append(pack)
                elif nm=='end452':
                    assert v==r['key']
                    if 'pre' in r:yield r
                    else:assert not r['receipts'] and not r['future']
                    r=None
    assert r is None
def shard(arg):
    phase,dir,r0,arms=arg;f=dir/r0['file'];raw=dir/f"raw_{r0['i']}.jsonl.gz"
    assert sha(f)==r0['data'] and sha(raw)==r0['raw'];irow=0;ct=Counter();examples={};roots=set()
    with np.load(V449/'learned'/'bank.npz') as b:bank={x:b[x] for x in ['mz','sz','zc']}
    with np.load(f,allow_pickle=False) as b:
        skip={'x','lp','features','mask'};arr={x:b[x] for x in b.files if x not in skip}
    for r in states(raw):
        root,k,w,i,h,b=r['key'];roots.add(root);src=r['src'];p=r['pub'];pre=r['pre'];F=p['F'];legal=np.flatnonzero(p['valid']);first=p['first'];g=src['g']
        assert src['root']==root and (src['w'],src['i'],src['h'],src['k'])==(w,i,h,k)
        qs,spent,af,co,nc,tt=r['seal'];co,nc,tt,af=map(np.array,(co,nc,tt,af));ix={q:j+1 for j,q in enumerate(qs)}
        assert pre['test']==qs and set(r['receipts'])=={(100,first),*((101,q) for q in qs)}
        sy={};bill={};observed={}
        for (t,q),pack in r['receipts'].items():
            ref,rr=unpack(pack);dd=dy(ref,rr,g,F,q);z=process(rr[F],rr[q],src['r']);c=price(ref,rr,F,q)
            if t==101:
                cc=signature(z,bank);sy[q]=cc*5+dd+2;bill[q]=c;observed[q]=dict(relative=int(dd),cluster=cc,trace_first3=z[:3].tolist(),price=c)
            else:assert t==100 and c==spent[0]==p['first_fee']
        assert spent[1:]==[spent[0]+bill[q] for q in qs]
        signs=np.zeros((5,16),'i2');prices=signs.copy()
        for j,batch in enumerate(r['confirm'],1):
            rr,aa=unpack(batch);assert set(aa)==set(legal)
            for a in legal:signs[j,a]=dy(rr,aa,g,F,a);prices[j,a]=price(rr,aa,F,a)
        sums=signs.cumsum(0);cost=prices.cumsum(0)
        for a in legal:
            d=sums[nc[:,a],a];assert np.array_equal(tt[:,a],d) and np.array_equal(af[:,a],np.where(d>0,a,F))
            assert np.array_equal(co[:,a],spent+cost[nc[:,a],a]) and (co[:,a]<=252).all()
        y=np.zeros((len(r['future']),16),'i2')
        for j,batch in enumerate(r['future']):
            rr,aa=unpack(batch)
            for a in aa:y[j,a]=dy(rr,aa,g,F,a)
        mean=y.mean(0);J=(1-co/252)*mean[af]
        pi=np.array(pre['p']);tab=np.array(pre['programs']);fixed=pre['fixed'];rival=pre['rival'];q=pre['top'];d0=pre['direct']
        assert np.isclose(pi.sum(1),1,atol=1e-6).all() and np.all(np.isin(tab,legal))
        ct['prospective_tables']+=1;ct['native_query_responses']+=len(qs);ct['audited_confirmation_paths']+=len(spent)*len(legal)
        if phase=='critic':
            for j in qs:
                assert j==arr['q'][irow] and root==arr['root'][irow]
                sel=tab[j,sy[j]];i1=ix[j]
                tar=[J[i1,sel]-J[0,d0],(co[i1,sel]-co[0,d0])/252,J[i1,sel]-J[i1,fixed[j]]]
                assert np.allclose(tar,arr['targets'][irow],rtol=1e-7,atol=1e-9);irow+=1;ct['checked_selected_targets']+=1
        else:
            assert root==arr['root'][irow] and [w,i,h,b]==list(arr['loc'][irow])
            if phase=='actor':
                for j in [*qs,-1]:
                    ai=ix[j] if j>=0 else 0;k0=j+1
                    assert np.array_equal(af[ai],arr['af'][irow,k0]) and np.array_equal(co[ai],arr['cost'][irow,k0])
                    if j>=0:assert sy[j]==arr['obs'][irow,j]
                assert np.allclose(mean,arr['Y'][irow]);ct['checked_actor_origins']+=1
            else:
                truearms=r['arms'];assert len(r['future'])==32
                assert truearms['forced_plan']==[q,int(tab[q,sy[q]])] and truearms['paid_fixed']==[q,fixed[q]] and truearms['rival_paid']==[q,rival[q]]
                assert truearms['self']==(truearms['forced_plan'] if pre['policy_buys'][0] else [-1,d0])
                for j,a in enumerate(arms):
                    z,n=truearms[a];ii=ix[z] if z>=0 else 0
                    assert arr['policy'][irow,j].tolist()==[n,int(af[ii,n]),int(co[ii,n]),spent[ii],int(nc[ii,n]),int(tt[ii,n]),z]
                    assert np.array_equal(y[:,af[ii,n]],arr['Y'][irow,j]);ct['checked_independent_applications']+=32
                fcast=arr['fore'][irow];assert np.isclose(fcast[6],pre['rival_delta'][q][sy[q]]) and np.isclose(fcast[7],pre['marginal_rival'][q])
                assert np.isclose(fcast[8],J[ix[q],rival[q]]-J[ix[q],fixed[q]])
                n=tab[q,sy[q]];a=fixed[q];ii=ix[q];yy=mean[af[ii,n]]-mean[af[ii,a]]
                group='better' if yy>0 else 'worse' if yy<0 else 'different_final_tied' if af[ii,n]!=af[ii,a] else 'different_nominee_only'
                if n!=a and group not in examples:
                    dif=tab[q]!=n;other=int(np.where(dif,pi[q],-1).argmax()) if dif.any() else None
                    ob=sy[q];describe=lambda s:dict(cluster=s//5,relative=s%5-2,p=pi[q,s],nominee=int(tab[q,s]))
                    examples[group]=dict(key=r['key'],q=q,F=F,model_would_buy=pre['policy_buys'][0],actual=observed[q],actual_preplan=describe(ob),
                        contrasting_preplan=describe(other) if other is not None else None,conditional=dict(n=int(n),a=int(af[ii,n]),verify=signs[1:1+nc[ii,n],n].tolist(),steps=int(co[ii,n]),future=mean[af[ii,n]]),
                        fixed=dict(n=int(a),a=int(af[ii,a]),verify=signs[1:1+nc[ii,a],a].tolist(),steps=int(co[ii,a]),future=mean[af[ii,a]]))
            irow+=1
    assert irow==len(arr.get('root',[]));ct['shards']+=1;return phase,ct,examples,roots
def main(o):
    contract=rd(o/'contract.json');result=rd(o/'result.json')
    assert all(sha(HERE/k)==v for k,v in contract['code'].items()) and rd(o/'ck'/'calibration.json')['actor']==sha(o/'ck'/'actor_final.pt')
    args=[];ct={x:Counter() for x in ('actor','critic','field')};roots={x:set() for x in ct};ex={}
    for phase in ct:
        for folder in sorted(o.glob(phase+'_*')):
            if folder.is_dir():
                for r in rd(folder/'manifest.json')['shards']:args.append((phase,folder,r,contract['arms']))
    with ProcessPoolExecutor(5) as pool:
        for phase,c,examples,rt in pool.map(shard,args):
            ct[phase].update(c);roots[phase]|=rt
            for k,v in examples.items():ex.setdefault(k,v)
    for a in ct:
        for b in ct:
            if a!=b:assert not roots[a]&roots[b]
        assert len(roots[a])==rd(o/(a+'_done.json'))['roots']
    assert ct['field']['prospective_tables']==result['cases']
    out=dict(counts=ct,roots={a:len(u) for a,u in roots.items()},phase_root_overlap=0,first_native_examples_by_future_sign=ex,
        actor_sha=sha(o/'ck'/'actor_final.pt'),calibration_sha=sha(o/'ck'/'calibration.json'))
    with (o/'receipt_readback.json').open('x',encoding='utf8') as f:json.dump(out,f,ensure_ascii=False,indent=2)
    print(json.dumps(ct),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('folder',type=Path);main(a.parse_args().folder.resolve())
