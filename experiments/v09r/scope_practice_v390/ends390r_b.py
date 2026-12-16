"""Retrospective diagnosis on the prospective V390R blind receipts, not an additional training or adoption rule."""
from transfer390 import E,B,K,np,json,gzip,read,save,torch,Learner,receipt_arrays,Path,ProcessPoolExecutor
from learner389 import encode
from collections import defaultdict,Counter
from scipy.stats import rankdata
def auc(v,positive):
    v=np.asarray(v);positive=np.asarray(positive,bool);a=int(positive.sum());b=len(v)-a
    if not a or not b:return (0.,0)
    return (float(rankdata(v)[positive].sum()-a*(a+1)/2),a*b)
def f(i):
    B.setup_cpu();torch.set_num_threads(1);r=E/'action1';d=E/'action1'/'ends2';cfg=read(E/'run1'/'start.json')['cfg'];state=torch.load(E/'run1'/str(i)/'frozen.pt',map_location='cpu',weights_only=False);rows=[]
    for k in K:
        m=Learner.from_state(state[k+'_active'],cfg)
        for j in range(2):
            p=r/str(i)/f'{j:03}_blind';t=k+'_'
            with np.load(p/'decisions_before.npz') as o:
                a=o[t+'case'];base=o[t+'base'];idx=np.flatnonzero(a!=base);keys=[tuple(z) for z in o[t+'ky'][idx]];allkeys=[tuple(z) for z in o[t+'ky']];allgo=o[t+'g'].copy();g=allgo[idx];pp=o[t+'phi'][idx,5];prior=o[t+'prior'][idx];dd=o[t+'delta'][idx];act=a[idx];ba=base[idx]
            if not len(idx):continue
            tk={key+(-1,) for key in allkeys}
            with gzip.open(p/'native_routes.jsonl.gz','rt',encoding='utf8') as h:
                raw={tuple(ky):receipt_arrays(tr,rc) for ky,_,tr,rc in map(json.loads,h) if tuple(ky) in tk}
            ob,q,e=zip(*(raw[key+(-1,)] for key in allkeys));batch=m.predict(encode(ob,q,e),allgo);pr={z:batch[z][idx] for z in ('pb','r')};bb=np.arange(4)[None,:,None];zz=np.arange(4)[None,None,:];loss=(bb&~zz)!=0;add=((zz&~bb)&g[:,None,None])!=0;Z=pr['pb'][:,:,None]*pr['r'][np.arange(len(g)),np.maximum(act,0)];pa=(Z*add).sum((1,2));ps=(Z*(add&~loss)).sum((1,2));pl=(Z*loss).sum((1,2));ppbad=(Z*(loss&add)).sum((1,2));safe=act<0
            for v in (pa,ps,pl,ppbad):v[safe]=0.
            assert np.allclose(ps-pl,pp,atol=2e-6)
            with np.load(p/'actual_bits.npz') as y:kb=y[t+'keep'][idx];bb1=y[t+'base_bits'][idx];ab=y[t+'case_bits'][idx]
            for n,key in enumerate(keys):
                b,v=int(kb[n]),int(ab[n]);gain=bool((v&~b)&g[n]);lost=bool(b&~v);rows.append(dict(i=i,k=k,j=j,root=int(key[0]),goal=int(g[n]),base=int(ba[n]),case=int(act[n]),actual_keep=b,actual_base=int(bb1[n]),actual_case=v,adds=gain,loses=lost,p_add=float(pa[n]),p_preserved_add=float(ps[n]),p_loss=float(pl[n]),p_loss_if_add=float(ppbad[n]/pa[n]) if pa[n]>0 else None,prior=float(prior[n]),learned=float(dd[n])))
    save(d/f'source_{i}.json',rows);return rows
def main():
    r=E/'action1';assert read(r/'exit.json')['complete'];cfg=read(r/'start.json');d=r/'ends2';d.mkdir();out=defaultdict(Counter);examples={};pair={1423660064,1423000102}
    with ProcessPoolExecutor(max_workers=6) as ex:
        kept=E/'action1'/'ends';done=[v for v in cfg['executed_sources'] if (kept/f'source_{v}.json').exists()];pending=[v for v in cfg['executed_sources'] if v not in done];save(d/'reused_reports.json',dict(previous=done,full_original_batch=pending));allrows=[read(kept/f'source_{v}.json') for v in done]+list(ex.map(f,pending))
        for rows in allrows:
            for r0 in rows:
                if r0['i']==3 and r0['k']=='T' and r0['root'] in pair:examples[str(r0['root'])]=r0
            for k in K:
                rr=[v for v in rows if v['k']==k and v['base']==-1 and v['case']>=0 and v['adds']];z=out[k];z['n']+=len(rr);z['lost']+=sum(v['loses'] for v in rr)
                for nm in ('p_loss','p_loss_if_add','prior','learned'):
                    rank=[v[nm] if nm.startswith('p_') else -v[nm] for v in rr];pos=[v['loses'] for v in rr];s,m=auc(rank,pos);z[nm+'_concordant']+=s;z[nm+'_pairs']+=m
    save(d/'summary.json',dict(analysis='post-hoc diagnostic; within-source ranking on actually gained target where old policy would keep',stats=out,examples=examples))
if __name__=='__main__':main()
