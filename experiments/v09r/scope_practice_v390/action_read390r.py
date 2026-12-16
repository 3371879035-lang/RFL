from read390 import E,K,js,dat,yof,Counter,defaultdict,np,json,gzip,argparse
def out(p,o):
    with p.open('x',encoding='utf8') as f:json.dump(o,f,ensure_ascii=False,allow_nan=False,indent=2)
def read(r,i,cfg,wire):
    s=r/str(i);fit={k:[] for k in K};G=defaultdict(Counter);ad={};evt={};regions={};goodcost=Counter();checkpoint={}
    def trained(k):
        if not fit[k]:return None,0.
        f,p,y=map(np.concatenate,zip(*fit[k]));return np.linalg.solve(f.T@f+4*np.eye(f.shape[1]),f.T@(y-p)),y.sum()/(4+len(y))
    for ph,ct in [('practice',2 if wire else 8),('trial',1),('blind',1 if wire else 2)]:
        regions[ph]=set()
        for j in range(ct):
            d=s/f'{j:03}_{ph}';o=dat(d/'decisions_before.npz');Z=dat(d/'actual_bits.npz');orig=js(d/'learners_before.json')
            with gzip.open(d/'native_routes.jsonl.gz','rt',encoding='utf8') as h:pool={tuple(ky):(bb,tr,rc) for ky,bb,tr,rc in map(json.loads,h)}
            needed=set();regions[ph].update(q[0] for q in pool);sg=goodcost;sg[ph+'/terminal_routes']+=len(pool);sg[ph+'/terminal_steps']+=sum(len(tr) for _,tr,_ in pool.values())
            for k in K:
                t=k+'_';f=o[t+'phi'];p=o[t+'prior'];a=o[t+'case'];b=o[t+'base'];sel=o[t+'sel'];keys=[tuple(v) for v in o[t+'ky'][sel]];go=o[t+'g'][sel];the,mu=trained(k);n=len(a);assert ((the is None and orig[k]['theta'] is None) or np.allclose(the,orig[k]['theta'])) and abs(mu-orig[k]['mean'])<1e-9
                v=p if the is None else p+f@the;assert np.allclose(v,o[t+'delta']);use=np.where(v>0,a,b);co=np.where(mu>0,a,b);assert np.array_equal(use,o[t+'used_context']) and np.array_equal(co,o[t+'used_constant'])
                seed=np.where(p>0,a,b);aa=dict(base=b,case=a,context=use,prior_only=seed,constant=co)
                if ph=='blind':
                    aa['selected']=use if ad[k] else b;assert np.array_equal(aa['selected'],o[t+'used_selected'])
                keep=np.array([pool[ky+(-1,)][0] for ky in keys],int);assert np.array_equal(Z[t+'keep'],keep);ys={}
                for u,action in aa.items():
                    ak=action[sel];bits=np.array([pool[ky+(int(ac),)][0] for ky,ac in zip(keys,ak)],int)
                    for ky,ac in zip(keys,ak):needed.update([ky+(-1,),ky+(int(ac),)])
                    if u!='prior_only':assert np.array_equal(bits,Z[t+u+'_bits'])
                    ys[u]=yof(keep,bits,go)
                dif=ys['case']-ys['base'];m=a[sel]!=b[sel];visited=o[t+'eligible_roots'];assert all(key[0]==visited[l] for key,l in zip(keys,sel))
                if ph=='practice':assert np.all(m) and len(set(sel))==len(sel)<=32
                else:assert np.array_equal(sel,np.arange(n))
                for u,ac in aa.items():
                    chosen=ac[sel]!=b[sel];du=ys[u]-ys['base'];c=G[ph+'/'+k+'/'+u];c.update(n=len(sel),disputes=int(m.sum()),take=int(chosen.sum()),rescued=int((ys[u]>0).sum()),harmed=int((ys[u]<0).sum()),net=int(ys[u].sum()),dnet=int(du.sum()),gains_taken=int((chosen&(dif>0)).sum()),loss_taken=int((chosen&(dif<0)).sum()),gains_missed=int((~chosen&(dif>0)).sum()),loss_avoided=int((~chosen&(dif<0)).sum()),diff_vs_prior=int((ac[sel]!=seed[sel]).sum()),dnet_vs_prior=int((ys[u]-ys['prior_only']).sum()))
                if ph=='practice' and len(sel):fit[k].append((f[sel],p[sel],dif))
                if ph=='trial':ad[k]=bool((ys['context']-ys['base']).sum()>0)
                if ph=='blind':
                    for n1 in np.flatnonzero((use[sel]!=seed[sel])&(dif!=0)):
                        l=sel[n1];taken=use[l]!=b[l];gain=(ys['context']-ys['prior_only'])[n1];tag=k+('/took' if taken else '/did_not_take')+('/better' if gain>0 else '/worse');evt.setdefault(tag,dict(source=i,panel=j,root=int(keys[n1][0]),goal=int(go[n1]),base=int(b[l]),candidate=int(a[l]),prior=float(p[l]),now=float(v[l]),endpoints=[int(keep[n1]),int(Z[t+'base_bits'][n1]),int(Z[t+'case_bits'][n1])],actual_candidate_minus_base=int(dif[n1])))
            assert pool.keys()==needed
        if ph=='practice':
            for k in K:
                t,mu=trained(k);frozen=js(s/'frozen_gate.json')[k];assert np.allclose(t,frozen['theta']) if t is not None else frozen['theta'] is None;assert abs(mu-frozen['mean'])<1e-10
        if ph=='trial':assert js(s/'adopt.json')==ad
    assert not (regions['practice']&regions['trial'] or regions['practice']&regions['blind'] or regions['trial']&regions['blind'])
    for k in K:
        for u in ('context','selected','prior_only','constant'):
            z=G['blind/'+k+'/'+u];anycase=G['blind/'+k+'/case'];z['random_same_count_expected_dnet']=float(z['take']/z['disputes']*anycase['dnet'] if z['disputes'] else 0.)
    return dict(scores=G,cost=goodcost,adopt=ad,examples=evt,i=i)
def main():
    pa=argparse.ArgumentParser();pa.add_argument('--wire',action='store_true');w=pa.parse_args().wire;r=E/('action_wire1' if w else 'action1');assert js(r/'exit.json')['complete'];cfg=js(r/'start.json');d=r/'readout';d.mkdir();S=defaultdict(Counter);cs=Counter();ex={};ad=Counter()
    for i in cfg['executed_sources']:
        z=read(r,i,cfg,w);out(d/f'source_{i}.json',z);cs.update(z['cost']);ad.update({k:int(v) for k,v in z['adopt'].items()})
        for k,v in z['scores'].items():S[k].update(v)
        for k,v in z['examples'].items():ex.setdefault(k,v)
    actual=js(r/'summary.json')
    for key,v in cs.items():assert v==actual['cost'][key]
    for key,v in S.items():
        if not key.endswith('/prior_only'):
            for tag in ('net','dnet','n','rescued','harmed'):assert v[tag]==actual['scores'][key][tag]
    out(d/'summary.json',dict(scores=S,native=cs,adopt=ad,examples=ex))
if __name__=='__main__':main()
