"""Independent public-frame, intervention, receipt and held-consequence readout. No new environment calls."""
from common366 import *
from analyze361b import independent_book,desc,near,weights,alternatives as alts,neural,play,effect
from collections import defaultdict
from scipy.special import expit
import json,csv
REP=R/'report'
def ballots(i,b,k,M,ok):
    rng=np.random.default_rng(np.random.SeedSequence([C['lottery_seed'],i,b,K.index(k)]));ids=rng.permutation(np.flatnonzero(ok))
    d=np.any(M!=M[:,:1],1);order=np.r_[ids[d[ids]],ids[~d[ids]]];boxes=[rng.permutation(order[j::N]) for j in range(N)]
    _,rep=np.unique(M.T,axis=0,return_index=True)
    return boxes,rng.random(N),np.sort(rep),max(1.,d.sum()/N)
def odds(m,A,k,rep,s,t,scale):
    different=np.any(A!=A[:,:1],axis=1)
    if k=='random' or not different.any():return np.ones(len(A))/len(A)
    eq=different/different.sum()
    if k=='dispute':return eq
    logits=np.zeros(len(rep)) if k=='static' else s[rep]*C['eta']/(scale*np.sqrt(t+1))
    w=np.exp(logits-logits.max());a=A[:,rep].astype(float);rank=(a@w)*((1.-a)@w)
    if k=='misbound':
        ix=np.flatnonzero(different);m=m.copy();m[ix]=m[np.roll(ix,1)]
    if k in ('consequence','misbound'):rank*=m
    return eq if not rank.sum() else C['floor']*eq+(1-C['floor'])*rank/rank.sum()
def choose(s,size):
    high=np.max(s);tied=np.flatnonzero(abs(s-high)<=1e-10)
    return min(tied.tolist(),key=lambda j:(size[j],j))
def precheck(bl,r,H,s,net,pr,new,i,b):
    js,idx,off,phi,q,m0=independent_book(r,bl);mm=B.state(i,C['origins'][b])
    pre=m0+phi@mm.theta;near(r['pre'],pre);ds=desc(r,bl,js,q,pre,np.maximum(0.,(phi*(phi@mm.P)).sum(1))**.5)
    hx=s['phi'];beta=phi@np.linalg.solve(np.linalg.inv(mm.P)+hx.T@hx,hx.T)
    _,ff=alts(net,s['x'],ds,pre,beta,s['u'],s['e']);near(r['full'],ff)
    obs=B.design(ds,pre,np.array(r['full']));hn,ln=neural(obs.astype(float),pr)
    z=rd(EV/f"{i}_{b}_{r['ph']}.npz");h,l=z['h'],z['l'];near(hn,h);near(ln,l)
    x=ds[:,:36];near(x,z['x'])
    val=(x-new['center'])/new['scale']
    for n in [0,2,4]:
        val=val@new[f'net.{n}.weight'].T+new[f'net.{n}.bias']
        if n!=4:val*=expit(val)
    p=expit(val);m,mu=z['m'],z['mu'];near(m,p[:,0]);near(mu,p[:,0]*(2*p[:,1]-1))
    orig=pre>0;ok=orig==(np.array(r['full'])>0);go=np.array(bl['goal'])[js]
    for k,v in [('root',r['ids']),('orig',orig),('ok',ok),('goal',go)]:assert np.array_equal(z[k],v)
    M={};sizes={}
    for k,Hk in H.items():
        vec=np.concatenate([Hk['W'][None,:,:],Hk['Ws']],axis=0)@V
        M[k]=orig[:,None]^(ok[:,None]&((l[:,-1]-l[:,0])[:,None]+h@vec.T>0))
        assert np.array_equal(np.packbits(M[k],axis=1,bitorder='little'),z[k]);sizes[k]=np.r_[0,Hk['mask'].sum(1)]
    bl.update(roots=r['ids'],ix=idx,offer=off,go=go,Z=orig,ok=ok,M=M,size=sizes,m=m,mu=mu,
              mold=q[:,2]+q[:,0],muold=q[:,2]-q[:,0])
def checked_path(bl,r):
    rid=r['r'];j=bl['index'][rid];before=bl['op'][j];reached=bl['arrival']['obs'][j];rc=r['rc'];tr=r['tr']
    k=None if r['slot'] is None else tuple(r['slot']);t=rc['t'];move=rc['b']
    assert (t==1 and move is None) if k is None else (k==(t,move) and t in (0,1) and move!=rc['k'])
    assert tr[0][:2]==before and tr[t][:3]==[rc['x'],rc['k'],rc['executed']]
    assert rc['submitted']==(rc['k'] if move is None else move) and all(s[0][0]==n for n,s in enumerate(tr))
    ps=bl['paths'][rid]
    if t==1:
        assert tr[1][:2]==reached
        if None in ps:assert tr[:1]==ps[None]['tr'][:1]
    assert int(not any(s[7] for s in tr) and not any(tr[-1][8]))+2*int(not any(s[6] for s in tr))==r['z']
    assert k not in ps;ps[k]=r
def fact(bl,j):
    rr=bl['roots'][j];ps=bl['paths'][rr];k=(1,int(bl['offer'][j]));assert set(ps)=={None,k}
    a,h=ps[None],ps[k];return int(effect(a['z'],h['z'],bl['go'][j])),len(a['tr']),len(h['tr']),int(a['z']),int(h['z'])
def panel(bl):
    assert set(bl['ids'])==set(bl['paths']);n=len(bl['roots']);u=np.full(n,-9,int);z=np.full((n,2),-1,int);steps=z.copy();fixed=Counter()
    for j,r in enumerate(bl['ids']):
        g=bl['ix'].get(r);ps=bl['paths'][r];t=bl['slot'][j]
        common=None if t<0 else play(t,bl['planned'][j] if t==0 else bl['arrival']['planned'][j])
        if g is None:
            assert set(ps)=={common};tr=ps[common];v=tr['z'];fixed.update(n=1,steps=len(tr['tr']),plus=int(common is not None),both=int(v==3),timely=int(bool(v&1)),intact=int(bool(v&2)))
        else:
            key=(1,int(bl['offer'][g]));assert common is None
            if bl['mask'][g]:u[g],steps[g,0],steps[g,1],z[g,0],z[g,1]=fact(bl,g)
            else:
                a=int(bl['Z'][g]);key=key if a else None;assert set(ps)=={key};tr=ps[key];z[g,a]=tr['z'];steps[g,a]=len(tr['tr'])
    return dict(u=u,z=z,steps=steps,f=fixed,mask=bl['mask'],Z=bl['Z'],M=bl['M'],n=len(bl['ids']),
                extra_prefix=fixed['plus']+int(np.sum(~bl['mask']&bl['Z'])))
def delta(M,g,y,mask):
    assert not np.any(M[~mask]!=g[~mask,None])
    return (M[mask].astype(int)-g[mask,None].astype(int)).T@y[mask]
def perf(p,M,j):
    a=M[:,j];g=M[:,0];Z=p['Z'];z=p['z'];ds=p['steps'];ix=np.arange(len(a))
    out=z[ix,a.astype(int)];steps=ds[ix,a.astype(int)];gg=ds[ix,g.astype(int)]
    assert np.all(out>=0) and np.all(steps>0) and np.all(gg>0)
    def outcomes(ref):
        different=a!=ref;assert not np.any(different&~p['mask'])
        return (a[different].astype(int)-ref[different].astype(int))*p['u'][different]
    net=outcomes(g);f=p['f']
    return dict(tasks=p['n'],vsG=int(net.sum()),vsZ=int(outcomes(Z).sum()),improved=int((net>0).sum()),worse=int((net<0).sum()),
        different=len(net),timely=f['timely']+int(np.count_nonzero(out&1)),intact=f['intact']+int(np.count_nonzero(out&2)),both=f['both']+int(np.count_nonzero(out==3)),
        route_steps=f['steps']+int(steps.sum()),pair_steps=f['steps']+f['plus']+int(gg.sum()+steps[a!=g].sum()+np.sum(a&g)),pair_episodes=p['n']+len(net))
def verify(i):
    B.setup_cpu();sn=weights(B.prev359.R/f'{i}_scope.pt');pn=weights(B.prev361.R/f'{i}_prior.pt');fn=weights(FIT/f'{i}.pt')
    b=0;ph='ask';seen=set();bl=None;done=False;cost=defaultdict(Counter)
    policy=[];questions=[];comp=[];confirm=[];cal=[];decisions=[];examples=[]
    with gzip.open(EV/f'{i}.jsonl.gz','rt',encoding='utf8') as stream:
        for ln in stream:
            r=json.loads(ln);ev=r['ev']
            if ev=='origin':assert b==0 and r['seed']==C['seed']+i
            elif ev=='open':
                assert bl is None and r['ph']==ph;ids=r['ids'];assert len(ids)==len(set(ids))==C['per_bout'][ph] and not seen.intersection(ids);seen.update(ids)
                if ph=='ask':
                    H={k:rd(HIST/f'{i}_{b}_{k}_6.npz') for k in K};s=rd(HIST/f'{i}_{b}_support.npz')
                    scores={};history={};meta={};prior={};askids=defaultdict(list);stage=0;want=None;cache={};chosen=None;retained=None;ixs={};costs={}
                    for book in [*H.values(),s]:assert not set(ids)&set(book.get('root',book.get('r')))
                bl=dict(r,index={r:j for j,r in enumerate(ids)},paths=defaultdict(dict));sealed=None;cost[ph]['roots']+=len(ids)
            elif ev=='arrive':assert r['ph']==ph and r['ids']==bl['ids'];bl['arrival']=r
            elif ev=='pre':
                assert r['ph']==ph and r['bout']==b and not bl['paths'];precheck(bl,r,H,s,sn,pn,fn,i,b)
                if ph=='ask':
                    for k,M in bl['M'].items():
                        meta[k]=ballots(i,b,k,M,bl['ok'])
                        prior[k]=choose((M.astype(int)-M[:,:1].astype(int)).T@bl['mu'],bl['size'][k])
                        for met in METHOD:
                            key=k,met;scores[key]=[np.zeros(M.shape[1]),np.zeros(M.shape[1])];history[key]=[(0,0,0)]
            elif ev=='forecast_alone':
                assert ph=='ask' and stage==0 and r['whole']==prior;sealed='questions'
            elif ev=='questions':
                assert ph=='ask' and sealed=='questions' and stage==r['t'] and want is None;want={};local={}
                for key,(observed,resid) in scores.items():
                    k,met=key;boxes,coins,rep,scale=meta[k];ix=boxes[stage];M=bl['M'][k];a=M[ix]
                    q=odds(bl['m'][ix],a,met,rep,observed,stage,scale);coin=coins[stage];z=int(np.searchsorted(np.cumsum(q),coin,'right'));z=min(z,len(q)-1);j=int(ix[z])
                    v=r['shown']['/'.join(key)]
                    assert (v['j'],v['root'],v['coin'],v['size'],v['previous'])==(j,bl['roots'][j],coin,len(ix),choose(observed,bl['size'][k]))
                    assert abs(q[z]-v['prob'])<1.e-9
                    want[key]=(j,ix,z,v['prob']);local[key]=j
                new={j for j,*_ in want.values()}-set(cache);allowed={bl['roots'][j] for j in new}
            elif ev=='path':
                assert r['ph']==ph and ((ph=='ask' and want is not None and r['r'] in allowed) or (ph!='ask' and sealed=='scope'))
                checked_path(bl,r);cost[ph]['completed']+=1;cost[ph]['episode_steps']+=len(r['tr'])
            elif ev=='feedback':
                assert r['t']==stage and ph=='ask' and want is not None and sorted(new)==r['fresh']
                for j in new:cache[j]=fact(bl,j)
                for key,(j,ix,z,q) in want.items():
                    k,met=key;obs,res=scores[key];M=bl['M'][k];sizes=bl['size'][k];mu=bl['mu'];u,n0,n1,z0,z1=cache[j]
                    d=M[ix].astype(int)-M[ix,:1].astype(int)
                    obs+=d[z]*(u/q);res+=d.T@mu[ix]+d[z]*((u-mu[j])/q)
                    oldh=history[key][-1];c=oldh[0]+n0+n1-1;h=choose(obs,sizes);ar=choose(res,sizes)
                    assert j not in askids[key];askids[key].append(j)
                    assert r['received']['/'.join(key)]==dict(j=j,u=u,n0=n0,n1=n1,cumulative=c,observed=h,residual=ar)
                    history[key].append((c,h,ar))
                    dis=int(np.any(d[z]));questions.append(dict(source=i,bout=b,k=k,method=met,t=stage+1,root=bl['roots'][j],m=float(bl['m'][j]),mu=float(mu[j]),
                        u=u,z0=z0,z1=z1,prob=q,disputed=dis,useful=int(dis and u!=0),disputed_options=int(np.any(d!=0,axis=1).sum()),cost=n0+n1-1,same_active=int(j==local[k,'active']),
                        same_consequence=int(j==local[k,'consequence']),different_readout=int(h!=ar),proposal_observed=h,proposal_residual=ar))
                stage+=1;want=None
            elif ev=='propose':
                assert ph=='ask' and stage==N and want is None and len(bl['paths'])==len(cache);expected={}
                for key,hist in history.items():
                    k,met=key;key2='/'.join(key);ns=dict(n6=6,n12=12,n18=18,s320=max(j for j,row in enumerate(hist) if row[0]<=320))
                    assert r['seen'][key2]==ns
                    for w,n in ns.items():
                        ixs[key2,w]=n;costs[key2,w]=min(hist[-1][0],320) if w=='s320' else hist[n][0]
                    for j,nm in [(1,'observed'),(2,'residual')]:expected[key2+'/'+nm]={w:hist[n][j] for w,n in ns.items()}
                for k in K:expected[k+'/prior/forecast']={w:prior[k] for w in C['cut']}
                assert expected==r['choices'];chosen=expected;cost[ph]['pairs']+=len(cache);cost[ph]['only_prefix']+=len(bl['ids'])-len(cache)
                ph='confirm';bl=None
            elif ev=='confirm_seal':
                assert ph=='confirm' and r['choices']==chosen and not bl['paths'];sealed='plan'
            elif ev=='blind_seal':
                assert ph=='blind' and r['proposed']==chosen and r['kept']==retained and not bl['paths'];sealed='plan'
            elif ev=='scope':
                assert sealed=='plan' and ph==r['ph'] and not bl['paths'];mask=np.zeros(len(bl['roots']),bool)
                for M in bl['M'].values():mask|=(M!=bl['Z'][:,None]).any(1)
                sample=[j for j in range(len(mask)) if bl['ok'][j] and not mask[j]][::8];mask[sample]=True
                assert r['pair']==np.flatnonzero(mask).tolist();bl['mask']=mask;sealed='scope'
            elif ev=='retain':
                assert bl is not None and ph=='confirm' and sealed=='scope';p=panel(bl);cost[ph]['only_prefix']+=p['extra_prefix'];kept={}
                for key,vals in chosen.items():
                    k,met,rule=key.split('/');a=p['M'][k];delta0=delta(a,a[:,0],p['u'],p['mask']);kept[key]={}
                    for when in C['confirm_keys']:
                        prop=vals[when];sel=prop if delta0[prop]>0 else 0;kept[key][when]=sel
                        v=perf(p,a,prop);confirm.append(dict(source=i,bout=b,k=k,method=met,rule=rule,when=when,proposed=prop,retained=sel,**v))
                assert r['choices']==kept;retained=kept;ph='blind';bl=None
            elif ev=='bout_end':
                assert ph=='blind' and r['bout']==b and sealed=='scope';p=panel(bl);cost[ph]['only_prefix']+=p['extra_prefix'];M=p['M']
                scopeK={k:(m!=m[:,:1]).any(1) for k,m in M.items()}
                for j in np.flatnonzero(p['mask']):
                    cal.append(dict(source=i,bout=b,root=bl['roots'][j],inU=int(scopeK['U'][j]),inT=int(scopeK['T'][j]),consensus=int(bl['ok'][j]),
                        m=float(bl['m'][j]),mu=float(bl['mu'][j]),old_m=float(bl['mold'][j]),old_mu=float(bl['muold'][j]),u=int(p['u'][j])))
                for key,vals in chosen.items():
                    k,met,rule=key.split('/');key2=k+'/'+met;m=M[k]
                    for w,j in vals.items():
                        for st,which in [('proposed',j)]+([('confirmed',retained[key][w])] if w in C['confirm_keys'] else []):
                            policy.append(dict(source=i,bout=b,k=k,method=met,rule=rule,when=w,stage=st,which=which,
                                queries=ixs.get((key2,w),0),practice_steps=costs.get((key2,w),0),**perf(p,m,which)))
                for k in K:
                    m=M[k];g=perf(p,m,0)
                    decisions.append(dict(source=i,bout=b,k=k,**g))
                    for w in C['confirm_keys']:
                        for st,plans in [('proposed',chosen),('confirmed',retained)]:
                            tests=[('consequence/observed',o+'/observed') for o in ('active','dispute','static','misbound','random')]
                            tests += [('consequence/residual',o) for o in ('consequence/observed','prior/forecast','active/residual','misbound/residual','dispute/residual')]
                            tests += [('consequence/observed','prior/forecast')]
                            tests += [(met+'/residual',met+'/observed') for met in ('active','dispute','random','static','misbound')]
                            for left,right in tests:
                                l=plans[k+'/'+left][w];rr=plans[k+'/'+right][w];d=m[:,l].astype(int)-m[:,rr].astype(int);mask=d!=0
                                assert not np.any(mask&~p['mask']);val=d[mask]*p['u'][mask]
                                comp.append(dict(source=i,bout=b,k=k,when=w,stage=st,left=left,right=right,same_policy=int(l==rr),changed=int(mask.sum()),
                                    better=int((val>0).sum()),worse=int((val<0).sum()),net=int(val.sum())))
                bl=None;ph='ask';b+=1
            elif ev=='end':
                assert b==len(C['origins']) and bl is None;fin=r['cost']
                assert fin['episodes']==sum(d['completed'] for d in cost.values()) and fin['steps']==sum(d['episode_steps'] for d in cost.values())
                assert fin['prefix_only_steps']==sum(d['only_prefix'] for d in cost.values()) and fin['ask_unique_pairs']==cost['ask']['pairs']
                assert fin['physical_steps']==fin['steps']+fin['prefix_only_steps'];done=True
            else:raise ValueError(ev)
    assert done;return dict(policies=policy,questions=questions,comparisons=comp,confirmations=confirm,calibration=cal,base=decisions,cost=cost)
def csvout(name,rows):
    with (REP/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    assert read(EV/'exit.json')['complete'];REP.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=C['workers']) as ex:allrows=list(ex.map(verify,C['sources']))
    for k in ['policies','questions','comparisons','confirmations','calibration','base']:csvout(k,[r for x in allrows for r in x[k]])
    cc=defaultdict(Counter)
    for out in allrows:
        for k,c in out['cost'].items():cc[k].update(c)
    save(REP/'account.json',dict(complete=True,source_count=len(allrows),cost=cc))
if __name__=='__main__':main()
