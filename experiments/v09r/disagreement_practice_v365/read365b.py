"""Derive all effects from sealed public actions and physically executed trajectories, not trainer scores."""
from base365b import *
from analyze361b import independent_book,desc,near,weights,alternatives as alts,neural,check_path,effect,play
from collections import defaultdict
import json,csv
REPORT=E/'report'
def ballot(i,b,k,M,ok):
    rng=np.random.default_rng(np.random.SeedSequence([C['lottery_seed'],i,b,HISTORIES.index(k)]))
    move=(M!=M[:,:1]).any(1);order=rng.permutation(np.flatnonzero(ok)).tolist()
    d=[j for j in order if move[j]];u=[j for j in order if not move[j]]
    boxes=[[] for _ in range(N)]
    for ix,j in enumerate(d+u):boxes[ix%N].append(j)
    boxes=[rng.permutation(z).astype(int) for z in boxes];coins=rng.random(N)
    # One prior per observed action signature, irrespective of policy ordering or copy count.
    cols={}
    for j,v in enumerate(M.T):cols.setdefault(v.tobytes(),j)
    return boxes,coins,list(cols.values()),max(1.,len(d)/N)
def odds(method,arr,ids,rep,sums,t,scale):
    a=arr[ids];di=(a!=a[:,:1]).any(1);n=len(a)
    if method=='random' or not di.any():return np.ones(n)/n
    eq=di/di.sum()
    if method=='dispute':return eq
    score=np.zeros(len(rep)) if method=='static' else sums[rep]*C['eta']/(scale*np.sqrt(1+t))
    w=np.exp(score-score.max());xx=a[:,rep].astype(float);s=(xx@w)*((1.-xx)@w)
    return eq if s.sum()==0 else C['floor']*eq+(1-C['floor'])*s/s.sum()
def choose(s,size):
    high=s.max()
    return min((j for j,x in enumerate(s) if abs(x-high)<=1e-10),key=lambda j:(size[j],j))
def quoted(q,coin):
    idx=np.flatnonzero(np.cumsum(q)>coin)
    return int(idx[0]) if len(idx) else len(q)-1
def public(bl,r,H,s,net,pr,i,b):
    js,idx,a,phi,q,m0=independent_book(r,bl);mm=B.state(i,C['origins'][b])
    pre=m0+phi@mm.theta;near(r['pre'],pre)
    ds=desc(r,bl,js,q,pre,np.maximum(0.,(phi*(phi@mm.P)).sum(1))**.5)
    hf=s['phi'];beta=phi@np.linalg.solve(np.linalg.inv(mm.P)+hf.T@hf,hf.T)
    _,full=alts(net,s['x'],ds,pre,beta,s['u'],s['e']);near(r['full'],full)
    obs=B.design(ds,pre,np.array(r['full']));hn,ln=neural(obs.astype(float),pr)
    z=rd(EV/f"{i}_{b}_{r['ph']}_actions.npz");h,l=z['h'],z['l'];near(hn,h);near(ln,l)
    orig=pre>0;ok=orig==(np.array(r['full'])>0);assert np.array_equal(z['root'],r['ids']) and np.array_equal(z['ok'],ok) and np.array_equal(z['orig'],orig)
    go=np.asarray(bl['goal'])[js];assert np.array_equal(go,z['goal'])
    M={};sizes={}
    for k,Hk in H.items():
        # Reconstruct candidates from original whole 3-way fitted weights, not cached change booleans.
        v=np.concatenate([Hk['W'][None,:,:],Hk['Ws']],axis=0)@np.array([-1.,0.,1.])
        M[k]=orig[:,None]^(ok[:,None]&((l[:,-1]-l[:,0])[:,None]+h@v.T>0))
        assert np.array_equal(np.packbits(M[k],axis=1,bitorder='little'),z[k])
        sizes[k]=[0]+Hk['mask'].sum(1).tolist()
    bl.update(roots=r['ids'],ix=idx,offer=a,go=go,ok=ok,Z=orig,M=M,sizes=sizes)
def sealpath(bl,r):
    rid=r['r'];z=bl['index'][rid];paths=bl['paths'][rid];ar=bl['arrival']
    key=check_path(r,bl['op'][z],ar['obs'][z],paths);assert key not in paths and (key is None)==(not paths)
    paths[key]=r
def realpair(bl,j):
    rid=bl['roots'][j];ps=bl['paths'][rid];k=(1,int(bl['offer'][j]))
    assert set(ps)=={None,k}
    a,bb=ps[None],ps[k];return effect(a['z'],bb['z'],bl['go'][j]),len(a['tr']),len(bb['tr']),a['z'],bb['z']
def panel(bl):
    assert set(bl['paths'])==set(bl['ids']);rows=[realpair(bl,j) for j in range(len(bl['roots']))];fixed=Counter()
    for ix,rid in enumerate(bl['ids']):
        t=bl['slot'][ix];key=None if t<0 else play(t,bl['planned'][ix] if t==0 else bl['arrival']['planned'][ix])
        if rid in bl['ix']:
            assert key is None;continue
        pp=bl['paths'][rid];assert set(pp)=={None,key};z=pp[key]['z']
        fixed.update(n=1,steps=len(pp[key]['tr']),both=int(z==3),timely=int(bool(z&1)),intact=int(bool(z&2)))
    u,n0,n1,z0,z1=np.array(rows).T
    return dict(u=u,n0=n0,n1=n1,z0=z0,z1=z1,f=fixed,n=len(bl['ids']),M=bl['M'],Z=bl['Z'])
def perf(p,M,j):
    a=M[:,j];g=M[:,0];u=p['u'];net=(a.astype(int)-g.astype(int))*u
    z=np.where(a,p['z1'],p['z0']);f=p['f'];ln=np.where(a,p['n1'],p['n0']);glen=np.where(g,p['n1'],p['n0']);diff=a!=g
    return dict(tasks=p['n'],vsG=int(net.sum()),vsZ=int(((a.astype(int)-p['Z'].astype(int))*u).sum()),
        improved=int((net>0).sum()),worsened=int((net<0).sum()),different=int(diff.sum()),
        timely=f['timely']+int(np.count_nonzero(z&1)),intact=f['intact']+int(np.count_nonzero(z&2)),both=f['both']+int(np.count_nonzero(z==3)),
        deployed_steps=f['steps']+int(ln.sum()),pair_steps=f['steps']+int(glen.sum()+ln[diff].sum()),
        pair_episodes=p['n']+int(diff.sum()))
def verify(i):
    B.setup_cpu();net=weights(B.prev359.R/f'{i}_scope.pt');pr=weights(B.prev361.R/f'{i}_prior.pt')
    phase='ask';b=0;bl=None;finished=False;allids=set();P=[];Q=[];Y=[];X=[];T=[];EX=[];cost=defaultdict(Counter)
    def reopen(r):
        ids=r['ids'];assert len(ids)==C['per_bout'][phase] and len(set(ids))==len(ids) and not allids.intersection(ids)
        allids.update(ids)
        for k in HISTORIES:assert not set(ids).intersection(H[k]['root']) and not set(ids).intersection(s['r'])
        return dict(r,index={rid:j for j,rid in enumerate(ids)},paths=defaultdict(dict))
    def common_snapshot(key,cut,t0,when):
        chosen,sc=records[key][t0][1:3];sel=ss[key]['idx'][:t0];M=ask['M'][key[0]]
        ix=np.array(sel,dtype=int);pats=M[ix].T;equals=(pats==pats[chosen]).all(1)
        full_pool=(M.T==M[:,chosen]).all(1)
        complete_cost=records[key][t0][0]
        charge=min(records[key][-1][0],int(when[1:])) if when.startswith('s') else complete_cost
        return dict(source=i,bout=b,history=key[0],method=key[1],when=when,queries=t0,extra_steps=complete_cost,choice=chosen,
            charged_extra_steps=charge,in_flight_steps=charge-complete_cost,
            practice_prefixes=C['per_bout']['ask'],observed_patterns=len(set(row.tobytes() for row in pats)),twins=int(equals.sum()-1),
            pool_patterns=len(keys[key[0]][2]),pool_twins=int(full_pool.sum()-1),
            tied_score=int(np.isclose(sc,max(sc),rtol=0,atol=1e-10).sum())),equals,full_pool
    with gzip.open(EV/f'{i}.jsonl.gz','rt',encoding='utf8') as stream:
        for ln in stream:
            r=json.loads(ln);ev=r['ev']
            if ev=='origin':assert r['seed']==C['seed']+i and b==0
            elif ev=='open':
                assert bl is None and phase==r['ph']
                if phase=='ask':
                    H={k:rd(HIST/f'{i}_{b}_{k}_6.npz') for k in HISTORIES};s=rd(HIST/f'{i}_{b}_support.npz')
                    stage=0;expected=None;prop={};K={};records={};ss={};keys={};dec=None
                bl=reopen(r);cost[phase]['scheduled']+=len(r['ids'])
            elif ev=='arrive':assert bl['ids']==r['ids'];bl['arrival']=r
            elif ev=='pre':
                assert r['ph']==phase and r['bout']==b and not bl['paths'];public(bl,r,H,s,net,pr,i,b)
                if phase=='ask':
                    for k,M in bl['M'].items():
                        keys[k]=ballot(i,b,k,M,bl['ok'])
                        for method in METHODS:
                            key=k,method;sc=np.zeros(M.shape[1]);ss[key]=dict(idx=[],sc=sc);records[key]=[(0,0,sc.copy())]
            elif ev=='questions':
                assert phase=='ask' and stage==r['round'] and expected is None
                expected={};picked={};discounted={}
                for k in HISTORIES:
                    boxes,coins,rep,scale=keys[k];M=bl['M'][k];ids=boxes[stage]
                    for method in METHODS:
                        key=k,method;sc=ss[key]['sc'];q=odds(method,M,ids,rep,sc,stage,scale)
                        v=r['choices'][k][method];off=quoted(q,coins[stage]);j=int(ids[off])
                        assert v['j']==j and v['coin']==coins[stage] and v['root']==bl['roots'][j] and abs(v['q']-q[off])<1e-10
                        assert v['prior']==choose(sc,bl['sizes'][k])
                        expected[key]=(j,v['q']);picked[key]=j
                        discounted[key]=int(np.count_nonzero((M[j,rep]!=M[j,0])))
                allowed={bl['roots'][j] for j,_ in expected.values()}
                # Different acquisition histories partition the same public pool independently. A root can reappear in a later round in ANOTHER arm.
                previous_paths={rid:bl['paths'].pop(rid) for rid in allowed if rid in bl['paths']}
            elif ev=='path':
                assert phase==r['ph'] and (phase!='ask' or (expected is not None and r['r'] in allowed))
                assert phase=='ask' or dec==phase
                sealpath(bl,r);cost[phase]['episodes']+=1;cost[phase]['episode_steps']+=len(r['tr'])
            elif ev=='feedback':
                assert phase=='ask' and r['round']==stage and expected is not None
                for key,(j,q) in expected.items():
                    k,method=key;M=bl['M'][k];u,n0,n1,z0,z1=realpair(bl,j);u=int(u)
                    cell=ss[key];sc=cell['sc'];sc+=(M[j].astype(int)-int(M[j,0]))*u/q
                    pickedwhole=choose(sc,bl['sizes'][k]);cum=records[key][-1][0]+n0+n1-1
                    v=r['seen']['/'.join(key)];assert (v['u'],v['received'],v['cumulative_extra_steps'],v['provisional'])==(u,bl['roots'][j],cum,pickedwhole)
                    cell['idx'].append(j);records[key].append((cum,pickedwhole,sc.copy()))
                    d=discounted[key];Q.append(dict(source=i,bout=b,history=k,method=method,round=stage+1,root=bl['roots'][j],u=u,base=z0,request=z1,
                        q=q,extra_steps=n0+n1-1,share_disagrees=d/len(keys[k][2]),disputed=int(d>0),nonneutral=int(u!=0),actionable_feedback=int(u!=0 and d>0),
                        same_static=int(picked[key]==picked[k,'static']),same_dispute=int(picked[key]==picked[k,'dispute']),same_random=int(picked[key]==picked[k,'random']),
                        whole_before=records[key][-2][1],whole_after=pickedwhole))
                for rid,prior_paths in previous_paths.items():
                    assert prior_paths==bl['paths'][rid]
                    cost[phase]['cached_base_reads']+=1;cost[phase]['cached_base_steps_in_log']+=len(prior_paths[None]['tr'])
                cost[phase]['pairs_by_round']+=len(allowed);expected=None;stage+=1
            elif ev=='propose':
                assert stage==N and expected is None and phase=='ask';ask=bl;bl=None
                assert all(len(v['idx'])==len(set(v['idx']))==N for v in ss.values())
                cost[phase]['distinct_pair_roots']+=len(ask['paths'])
                cost[phase]['uncompleted_prefixes']+=len(ask['ids'])-len(ask['paths']);snap={}
                for key,arr in records.items():
                    ix={**{'n'+str(n):n for n in C['check_counts']},**{'s'+str(c):max(j for j,v in enumerate(arr) if v[0]<=c) for c in C['extra_step_budgets']}}
                    name='/'.join(key);assert ix==r['number_seen'][name];snap[name]=ix
                    prop[name]={k:arr[j][1] for k,j in ix.items()}
                assert prop==r['chosen'];phase='confirm';dec=None
            elif ev=='confirm_seal':
                assert phase=='confirm' and prop==r['choices'] and not bl['paths'] and r['keys']==C['confirm_keys'];dec=phase
            elif ev=='retain':
                assert phase=='confirm';con=panel(bl);bl=None;K={}
                for key in ss:
                    name='/'.join(key);M=con['M'][key[0]];K[name]={}
                    for w in C['confirm_keys']:
                        j=prop[name][w];v=perf(con,M,j);K[name][w]=j if v['vsG']>0 else 0
                        T.append(dict(source=i,bout=b,history=key[0],method=key[1],when=w,proposed=j,retained=K[name][w],**v))
                assert K==r['kept'];phase='blind';dec=None
            elif ev=='blind_seal':
                assert phase=='blind' and prop==r['proposed'] and K==r['kept'] and not bl['paths'];dec=phase
            elif ev=='close_bout':
                assert phase=='blind' and r['bout']==b;d=panel(bl)
                for key in ss:
                    k,m=key;name='/'.join(key);M=d['M'][k];size=len(ask['sizes'][k]);sums=(M.astype(int)-M[:,:1].astype(int)).T@d['u']
                    for when,n in snap[name].items():
                        row,eq,fp=common_snapshot(key,0,n,when);j=prop[name][when];assert row['choice']==j
                        for tag,e in [('try',eq),('pool',fp)]:
                            sub=M[:,e].T
                            row[tag+'_twins_differ_blind_actions']=int(np.any(sub!=M[:,j]))
                            row[tag+'_twins_differ_blind_net']=int(np.ptp(sums[e])>0)
                        row.update(candidates=size,blind_oracle_best=int(max(sums)),chosen_blind=int(sums[j]),
                            best_blind_within_ask_twins=int(max(sums[eq])),worst_blind_within_ask_twins=int(min(sums[eq])),
                            best_blind_within_pool_twins=int(max(sums[fp])),worst_blind_within_pool_twins=int(min(sums[fp])))
                        X.append(row)
                        for label,jj in [('proposed',j)]+([('confirmed',K[name][when])] if when in C['confirm_keys'] else []):
                            v=perf(d,M,jj);P.append(dict(source=i,bout=b,history=k,method=m,when=when,policy=label,choice=jj,**v))
                    for when in ('n18','s320'):
                        if m!='active':continue
                        for label,choices in [('proposed',prop),('confirmed',K)]:
                            left=choices[name][when]
                            for other in ['random','dispute','static']:
                                right=choices[k+'/'+other][when];diff=(M[:,left].astype(int)-M[:,right].astype(int))*d['u']
                                Y.append(dict(source=i,bout=b,history=k,when=when,policy=label,against=other,net=int(diff.sum()),
                                    changed=int((M[:,left]!=M[:,right]).sum()),better=int((diff>0).sum()),worse=int((diff<0).sum())))
                phase='ask';b+=1;bl=None
            elif ev=='end':
                got=r['cost'];assert b==len(C['origins']) and bl is None and got['episodes']==sum(v['episodes'] for v in cost.values())
                assert got['steps']==sum(v['episode_steps'] for v in cost.values()) and got['unique_paired_ask']==cost['ask']['pairs_by_round']
                assert got['physical_steps_including_screen']==got['steps']+cost['ask']['uncompleted_prefixes']-cost['ask']['cached_base_reads']
                for ph,vv in cost.items():
                    vv['physically_finished_episodes']=vv['episodes']-vv['cached_base_reads']
                    vv['physical_environment_steps']=vv['episode_steps']-vv['cached_base_steps_in_log']+vv['uncompleted_prefixes']
                finished=True
            else:raise ValueError(ev)
    assert finished;return dict(p=P,q=Q,cmp=Y,diagnosis=X,confirm=T,cost=dict(cost))
def csvout(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
def main():
    assert read(EV/'exit.json')['complete'];REPORT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=C['workers']) as ex:out=list(ex.map(verify,C['sources']))
    for k in ['p','q','cmp','diagnosis','confirm']:csvout(REPORT/(k+'.csv'),[j for a in out for j in a[k]])
    cost=defaultdict(Counter)
    for a in out:
        for ph,v in a['cost'].items():cost[ph].update(v)
    save(REPORT/'account.json',dict(complete=True,sources=len(out),cost=cost))
if __name__=='__main__':main()
