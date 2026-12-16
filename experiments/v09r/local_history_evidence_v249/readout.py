"""Read only saved interactions. NumPy reference arithmetic; no learner or simulator imports."""
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median
import numpy as np

HERE=Path(__file__).resolve().parent
C=json.loads((HERE/'contract.json').read_bytes())
SEEDS=list(range(C['seed_first'],C['seed_last_inclusive']+1))

def load(p): return json.loads(Path(p).read_bytes())
def write(p, obj):
    with p.open('x',encoding='utf8') as f: json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)

def close(got,want,errors,key,tol=2e-5):
    d=float(np.max(np.abs(np.asarray(got)-want)))
    if not d<=tol: raise ValueError((key,got,np.asarray(want).tolist(),d))
    errors[key]=max(d,errors.get(key,0.))

def reconstruct(task,seed,arm,folder,meta,errors,hashes):
    rng=np.random.default_rng(seed)
    perm=rng.permutation(3); ctx=rng.choice([-1.,1.],128)
    rng.uniform(-1.,1.,128); nuisance=rng.uniform(-.15,.15,(128,2)); noise=rng.random(128)
    draws=np.random.default_rng(C['action_seed_offset']+seed)
    mix=arm in ('local_evidence','fixed_half')
    src=np.empty((256,5)); act=np.empty(256,int); episode=np.empty(256,int)
    targets=np.empty(256); deltas=np.empty(256)
    n=used=ep=step=0; pending=[]
    scores=[]; starts=[]; choices=[]; share=[]; discord=[]; which=[]
    with gzip.open(folder/(arm+'.jsonl.gz'),'rt',encoding='utf8') as f:
        for line in f:
            r=json.loads(line); e=r['event']; a=e['action']; v=r['value_before']
            assert (r['ep'],r['step'],e['id'],r['goal'])==(ep,step,str(n),[1.,0.])
            if not step:
                first=a; starts.append(float(ctx[ep])); choices.append(a)
                x=np.array([ctx[ep],0,0,*nuisance[ep]],dtype=np.float32)
                if task=='nuisance_shift' and ep>=64: x[3]+=2; x[4]-=2
            assert np.array_equal(e['source'],x)
            draw=draws.random()
            assert r['draw']==draw
            if arm=='v235_age':
                q=np.asarray(v['q']); p=np.exp((q-q.max())/.15); p=.85*p/p.sum()+.15/3
            else:
                k=np.exp(-4*np.abs(src[:used]-x).sum(1))
                actions=act[:used]; idx=episode[:used]*3+actions
                u=k/np.maximum(1,np.bincount(idx,weights=k)[idx])
                age=ep-1-episode[:used]
                def value(tau):
                    w=u*np.exp(-age/tau)
                    aa=1+np.bincount(actions,weights=w*targets[:used],minlength=3)
                    bb=1+np.bincount(actions,weights=w*(1-targets[:used]),minlength=3)
                    return aa/(aa+bb)
                if mix:
                    ml=value(32.); ms=value(4.)
                    z=np.bincount(actions,weights=u*np.exp(-age/12.)*deltas[:used],minlength=3)
                    s=1/(1+np.exp(-z)) if arm=='local_evidence' else np.full(3,.5)
                    m=(1-s)*ml+s*ms
                    for key,calc in [('long',ml),('short',ms),('log_odds',z),('short_share',s)]:
                        close(v[key],calc,errors,key)
                    if not step:
                        orig=perm[int(ctx[ep]>0)]
                        share.append(v['short_share'][orig])
                        sh=np.array(v['short']);lh=np.array(v['long'])
                        sa=sh==sh.max();la=lh==lh.max()
                        dis=not np.any(sa & la); discord.append(dis)
                        which.append(0 if not dis else (1 if sa[a] else (2 if la[a] else 3)))
                else: m=value(32. if arm=='v248_long32' else 4.)
                close(v['mean'],m,errors,'mean')
                # Execute the actual float32 wire after comparing it with independent float64 math.
                native=np.asarray(v['mean']); p=(native==native.max()).astype(float); p/=p.sum()
                assert m[a]>=m.max()-2e-5
            close(r['policy'],p,errors,'policy')
            assert a==int(np.searchsorted(np.cumsum(r['policy']),draw,side='right'))
            if task=='delayed' and step==0:
                terminal=False;facts=[0.,0.]
                nx=x.copy();nx[1]=1;nx[2]=a-1
            else:
                ci=int(ctx[ep]>0)
                if ep>=64 and (task in ('rule_reversal','stochastic_reversal') or
                                (task=='localized_reversal' and ci==1)): ci=(ci+1)%3
                ok=a==perm[ci]
                if task=='delayed': ok=first==perm[ci] and a==perm[(ci+2)%3]
                if task in ('stochastic','stochastic_reversal'): ok=noise[ep]<(.8 if ok else .2)
                facts=[float(ok),float(not ok)];terminal=True;nx=x.copy();nx[1]=step+1
            assert e['terminal']==terminal and e['feedback']==facts and r['score']==facts[0] and np.array_equal(e['next'],nx)
            pending.append((n,x,a,facts[0],ms[a] if mix else .5,ml[a] if mix else .5))
            n+=1; step+=1; x=nx
            if terminal:
                ret=0.; ys=[]
                for _,_,_,y,_,_ in reversed(pending): ret=y+.95*ret;ys.append(ret)
                ys.reverse(); ds=[]
                for (i,xi,ai,_,ps,pl),y in zip(pending,ys):
                    d=y*(np.log(ps)-np.log(pl))+(1-y)*(np.log1p(-ps)-np.log1p(-pl))
                    src[used]=xi;act[used]=ai;episode[used]=ep
                    targets[used]=y;deltas[used]=d;used+=1;ds.append(float(d))
                if mix:
                    cc=r['completed_score']
                    assert cc['ids']==[str(row[0]) for row in pending]
                    close(cc['targets'],np.array(ys),errors,'target');close(cc['deltas'],np.array(ds),errors,'log_score')
                else: assert r['completed_score'] is None
                pending=[]; ep+=1;step=0;scores.append(facts[0])
            else: assert r['completed_score'] is None
    assert ep==meta['episodes']==128 and used==n==meta['events'] and not pending
    assert sum(scores)==meta['successes'] and meta['score_rows']==(n if mix else 0)
    assert meta['weights_before']==meta['weights_after']==hashes[arm]
    successes=np.array(scores); ac=np.array(choices); xx=np.array(starts); old=perm[(xx>0).astype(int)]
    ans={key:float(successes[lo:hi].mean()) for key,(lo,hi) in C['windows_zero_based'].items()}
    ans['successes']=int(successes.sum()); ans['events']=n
    # Same-seed, same-action-draw stationary and switch worlds must agree before the hidden switch.
    ans['before64_signature']=hashlib.sha256(np.c_[ac[:64],successes[:64]].astype('uint8').tobytes()).hexdigest()
    if task in ('rule_reversal','localized_reversal'):
        lat=[]
        for cx in ([1.] if task=='localized_reversal' else [-1.,1.]):
            local=np.where((np.arange(128)>=64)&(xx==cx))[0]
            alt=np.flatnonzero(ac[local]!=old[local])
            lat.append(dict(context=cx,previous_action_failures=int(alt[0]) if len(alt) else len(local),censored=not bool(len(alt))))
        ans['old_run']=lat;ans['old_acts_first8']=int(np.sum(ac[64:72]==old[64:72]))
        if task=='localized_reversal':
            for cx,label in [(1.,'changed'),(-1.,'unchanged')]:
                ix=(xx[64:96]==cx);ans[label+'_post32']=float(successes[64:96][ix].mean()) if np.any(ix) else None
    if mix:
        def describe(lo,hi):
            return dict(mean_short_share_on_prechange_optimal=float(np.mean(share[lo:hi])),
                        disjoint_best_sets=int(sum(discord[lo:hi])),
                        choose_short_on_disagreement=which[lo:hi].count(1),
                        choose_long_on_disagreement=which[lo:hi].count(2), choose_neither=which[lo:hi].count(3))
        ans['mechanism']={k:describe(lo,hi) for k,(lo,hi) in {'pre8':(56,64),'post8':(64,72),'post32':(64,96),'last32':(96,128)}.items()}
    return ans


def main():
    run=HERE/C['output'];out=HERE/'analysis1';out.mkdir()
    native=load(run/'native.json');pins=load(run/'inputs.json')
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in pins.items())
    start=load(run/'start.json'); prior=HERE.parent/'outcome_practice_v248'
    first=load(run/f'rule_reversal_{SEEDS[0]}'/'runs.json')
    hashes={x['arm']:x['weights_before'] for x in first}
    assert hashes['local_evidence']==hashes['fixed_half']==start['model_hash']
    assert hashes['v248_long32']==start['base_hash']==load(prior/'run1/models.json')['outcome_hash']
    assert hashes['v235_age']==load(prior/'run1/delayed_1231/v235_soft.json')['weights_before']['backbone']
    data={}; errors={}; events=runs=0
    for t in C['tasks']:
        data[t]={v:{} for v in C['arms']}
        for s in SEEDS:
            f=run/f'{t}_{s}'
            for r in load(f/'runs.json'):
                v=r['arm'];assert (r['task'],r['seed'])==(t,s) and s not in data[t][v]
                rec=reconstruct(t,s,v,f,r,errors,hashes)
                data[t][v][s]=rec; events+=rec['events'];runs+=1
        print(f'{t}: stored trajectories checked',flush=True)
    assert runs==native['runs']==960 and events==native['actions']==143360 and runs*128==native['episodes']==122880
    for s in SEEDS:
        for a in C['arms']:
            for ts in [('stochastic','stochastic_reversal'),('localized_reversal','rule_reversal','nuisance_shift')]:
                assert len({data[t][a][s]['before64_signature'] for t in ts})==1
    boot=np.random.default_rng(C['bootstrap_seed']).integers(len(SEEDS),size=(C['bootstrap_draws'],len(SEEDS)))
    by_task={}; pairs={}; latency={}; mech={}; local={}
    for t,table in data.items():
        by_task[t]={};pairs[t]={}
        for a,d in table.items():
            by_task[t][a]={w:float(np.mean([row[w] for row in d.values()])) for w in C['windows_zero_based']}
            if 'old_run' in d[SEEDS[0]]:
                lr=[i for row in d.values() for i in row['old_run']]
                latency.setdefault(t,{})[a]=dict(contexts=len(lr),median_lower_bound=float(median(i['previous_action_failures'] for i in lr)),
                     censored=sum(i['censored'] for i in lr),old_choices_first8_per_all=int(sum(row['old_acts_first8'] for row in d.values())))
            if t=='localized_reversal':
                local[a]={w:float(np.mean([r[w] for r in d.values() if r[w] is not None])) for w in ('changed_post32','unchanged_post32')}
            if a=='local_evidence':
                mech[t]={}
                for w in ('pre8','post8','post32','last32'):
                    rows=[row['mechanism'][w] for row in d.values()]
                    mech[t][w]={k:(float(np.mean([r[k] for r in rows])) if k.startswith('mean') else sum(r[k] for r in rows)) for k in rows[0]}
        for comp in [*C['mechanism_contrasts'],'local_evidence-v235_age','short4-fixed_half','short4-v235_age']:
            l,r=comp.split('-');pairs[t][comp]={}
            for w in list(C['windows_zero_based'])+(['changed_post32','unchanged_post32'] if t=='localized_reversal' else []):
                ds=np.array([table[l][s][w]-table[r][s][w] for s in SEEDS])*100
                lo,hi=np.quantile(ds[boot].mean(axis=1),[.025,.975])
                pairs[t][comp][w]=dict(pp=float(ds.mean()),ci95_pp=[float(lo),float(hi)],win_tie_loss=[int(sum(ds>0)),int(sum(ds==0)),int(sum(ds<0))])
    write(out/'per_seed.json',data)
    result=dict(counts=native,tasks=by_task,paired=pairs,old_action_runs=latency,localized_post=local,
                mechanism=mech,unit='32 paired fixed world seeds per cell; descriptive percentile intervals, not multiplicity-adjusted',
                review=dict(events=events,episodes=runs*128,runs=runs,inputs_unchanged=len(pins),max_numeric_differences=errors,
                            weights=hashes,old_v235='bound original implementation and weights; did not replay its inner Q planner',
                            baseline_prefix_matches=True,new_environment_steps=0))
    write(out/'summary.json',result)
    print(json.dumps(result['review'],ensure_ascii=False),flush=True)

if __name__=='__main__': main()
