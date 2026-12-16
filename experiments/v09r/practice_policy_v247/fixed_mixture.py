"""Only the missing fixed-mixture arms; original five runs remain untouched."""
from concurrent.futures import ProcessPoolExecutor,as_completed
import gzip,hashlib,json,sys,time
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
WINDOWS={'first32':(0,32),'middle32':(32,64),'post_early32':(64,96),'last32':(96,128),'all':(0,128)}

def write(path,value):
    with Path(path).open('x',encoding='utf-8') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)

def worker(ti,task,seed,c,output):
    import torch
    from program import make_backbone,execution_policy,weight_hash,load_module
    torch.set_num_threads(1)
    tasks=load_module('v247_mixture_worlds',HERE.parent/'transfer_credit_program_v238/tasks.py')
    folder=Path(output)/f'{task}_{seed}';folder.mkdir();runs=[]
    for variant in c['variants']:
        net,memory,mode=make_backbone(variant,c);before=weight_hash(net)
        world=tasks.World(task,seed,c['episodes_per_run'])
        arng=np.random.default_rng(c['action_rng_base']+seed+1000*ti)
        hrng=np.random.default_rng(c['mixture_rng_base']+seed+1000*ti)
        episodes=[];started=time.monotonic()
        with gzip.open(folder/f'{variant}.jsonl.gz','xt',encoding='utf-8',compresslevel=2) as f:
            for ep in range(c['episodes_per_run']):
                x,goal=world.reset(ep);head_draw=float(hrng.random());head=int(head_draw<c['head_probability'])
                step=0;done=False
                while not done:
                    p=net(x,goal,memory,mode)
                    policy=execution_policy(p,head).numpy().astype(float);policy/=policy.sum()
                    draw=float(arng.random());action=int(np.searchsorted(np.cumsum(policy),draw,side='right'))
                    nxt,facts,done,score=world.step(action)
                    memory.observe(f'{task}/{seed}/{variant}/{ep}/{step}',x,action,facts,nxt,done,p)
                    row=dict(episode=ep,step=step,event=memory.rows[-1],goal=goal.tolist(),q=p['q'].tolist(),
                        original_policy=p['probabilities'].tolist(),policy=policy.tolist(),draw=draw,head=head,
                        head_draw=head_draw if step==0 else None,score=score,memory_events_after=len(memory),parameter_updates=0)
                    f.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
                    x=nxt;step+=1
                episodes.append(dict(episode=ep,success=float(score),head=head,steps=step))
        after=weight_hash(net);assert before==after
        result=dict(task=task,seed=seed,variant=variant,episodes=episodes,actual_actions=len(memory),
            weights_before=before,weights_after=after,parameter_updates=0,wall_seconds=time.monotonic()-started)
        for w,(lo,hi) in WINDOWS.items():result[w]=float(np.mean([e['success'] for e in episodes[lo:hi]]))
        result['greedy_head_fraction']={w:float(np.mean([e['head'] for e in episodes[lo:hi]])) for w,(lo,hi) in WINDOWS.items()}
        write(folder/f'{variant}.json',result);runs.append(result)
    return runs

def run():
    c=json.loads((HERE/'mixture_contract.json').read_text(encoding='utf-8'));out=HERE/c['run_directory'];out.mkdir()
    pins=json.loads((HERE/'run1/inputs.json').read_text(encoding='utf-8'))
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in pins.items())
    for name in ['fixed_mixture.py','mixture_contract.json','MIXTURE_COMPARISON.md']:
        p=HERE/name;pins[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
    write(out/'inputs.json',pins);runs=[];start=time.monotonic()
    with ProcessPoolExecutor(max_workers=c['workers']) as pool:
        futures=[pool.submit(worker,ti,t,s,c,str(out)) for ti,t in enumerate(c['tasks']) for s in c['seeds']]
        for i,f in enumerate(as_completed(futures),1):
            runs.extend(f.result())
            if i%16==0:print(f'Completed {i}/{len(futures)}; seconds={time.monotonic()-start:.1f}',flush=True)
    assert sum(len(r['episodes']) for r in runs)==c['actual_episode_budget']
    assert sum(r['actual_actions'] for r in runs)==c['actual_action_budget']
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in pins.items())
    summary={t:{} for t in c['tasks']}
    for t in c['tasks']:
        for variant in c['variants']:
            rs=[r for r in runs if r['task']==t and r['variant']==variant]
            summary[t][variant]={w:float(np.mean([r[w] for r in rs])) for w in (*WINDOWS,'wall_seconds')}
            summary[t][variant]['per_seed']={str(r['seed']):{w:r[w] for w in WINDOWS} for r in rs}
    write(out/'result.json',dict(summary=summary,runs=len(runs),actual_episodes=sum(len(r['episodes']) for r in runs),
        actual_actions=sum(r['actual_actions'] for r in runs),inputs_unchanged=True,parameter_updates=0,elapsed_seconds=time.monotonic()-start))

def review():
    c=json.loads((HERE/'mixture_contract.json').read_text(encoding='utf-8'));out=HERE/c['run_directory']
    pins=json.loads((out/'inputs.json').read_text(encoding='utf-8'))
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in pins.items())
    result=json.loads((out/'result.json').read_text(encoding='utf-8'));main=json.loads((HERE/'run1/result.json').read_text(encoding='utf-8'))
    records=episodes=0
    for ti,t in enumerate(c['tasks']):
        for seed in c['seeds']:
            erng=np.random.default_rng(seed);perm=erng.permutation(3);contexts=erng.choice([-1.,1.],128)
            erng.uniform(-1.,1.,128);nuisance=erng.uniform(-.15,.15,(128,2));noise=erng.random(128)
            for variant in c['variants']:
                folder=out/f'{t}_{seed}';rr=json.loads((folder/f'{variant}.json').read_text(encoding='utf-8'))
                old=json.loads((HERE/'run1'/f'{t}_{seed}'/(variant.replace('mixture','soft')+'.json')).read_text(encoding='utf-8'))
                assert rr['weights_before']==rr['weights_after']==old['weights_before']
                arng=np.random.default_rng(c['action_rng_base']+seed+1000*ti);hrng=np.random.default_rng(c['mixture_rng_base']+seed+1000*ti)
                ep=step=n=0;scores=[];heads=[]
                with gzip.open(folder/f'{variant}.jsonl.gz','rt',encoding='utf-8') as f:
                    for line in f:
                        row=json.loads(line);e=row['event'];a=e['action']
                        assert (row['episode'],row['step'],row['memory_events_after'])==(ep,step,n+1)
                        assert e['id']==f'{t}/{seed}/{variant}/{ep}/{step}' and row['goal']==[1.,0.]
                        if step==0:
                            hd=float(hrng.random());head=int(hd<c['head_probability']);assert row['head_draw']==hd
                            x=np.array([contexts[ep],0.,0.,*nuisance[ep]],np.float32)
                            if t=='nuisance_shift' and ep>=64:x[3]+=2.;x[4]-=2.
                        else:assert row['head_draw'] is None
                        assert row['head']==head;np.testing.assert_array_equal(e['source'],x)
                        q=np.array(row['q']);base=np.array(row['original_policy']);ex=np.exp((q-q.max())/c['model']['temperature'])
                        expected=(1-c['model']['exploration'])*ex/ex.sum()+c['model']['exploration']/3
                        np.testing.assert_allclose(base,expected,atol=3e-7)
                        p=base if head==0 else (q==q.max()).astype(float);p=p/p.sum()
                        np.testing.assert_allclose(row['policy'],p,atol=1e-8)
                        draw=float(arng.random());assert row['draw']==draw
                        assert a==int(np.searchsorted(np.cumsum(row['policy']),draw,side='right'))
                        if t=='delayed' and step==0:
                            first=a;x[1]=1.;x[2]=a-1.;facts=[0.,0.];terminal=False
                        else:
                            ci=int(contexts[ep]>0)
                            if t in ('rule_reversal','stochastic_reversal') and ep>=64:ci=(ci+1)%3
                            ok=a==perm[ci]
                            if t=='delayed':ok=first==perm[ci] and a==perm[(ci+2)%3]
                            if t=='stochastic_reversal':ok=noise[ep]<(.8 if ok else .2)
                            facts=[float(ok),float(not ok)];x[1]=step+1;terminal=True
                        np.testing.assert_array_equal(e['next'],x)
                        assert e['feedback']==facts and e['terminal']==terminal and row['score']==facts[0]
                        n+=1;records+=1
                        if terminal:scores.append(facts[0]);heads.append(head);ep+=1;episodes+=1;step=0
                        else:step+=1
                assert ep==128 and n==rr['actual_actions']
                for w,(lo,hi) in WINDOWS.items():
                    assert float(np.mean(scores[lo:hi]))==rr[w]==result['summary'][t][variant]['per_seed'][str(seed)][w]
                    assert float(np.mean(heads[lo:hi]))==rr['greedy_head_fraction'][w]
    assert (episodes,records)==(16384,20480)
    comparisons={}
    for t in c['tasks']:
        comparisons[t]={}
        for base in ('v235','v246'):
            comparisons[t][base]={}
            for w in WINDOWS:
                ds=[main['summary'][t][base+'_practice']['per_seed'][str(seed)][w]-result['summary'][t][base+'_mixture']['per_seed'][str(seed)][w] for seed in c['seeds']]
                comparisons[t][base][w]=dict(percentage_points=100*float(np.mean(ds)),per_seed=dict(zip(map(str,c['seeds']),ds)),positive=sum(x>0 for x in ds),ties=sum(x==0 for x in ds),negative=sum(x<0 for x in ds))
    report=dict(status='fixed_mixture_raw_actions_world_results_and_pairing_match',episodes=episodes,records=records,
        comparisons=comparisons,inputs_unchanged=len(pins),new_environment_calls=0,parameter_updates=0,
        limit='Post-result supplemental control, same-agent NumPy review, not separate preregistered scientific confirmation. Tests fixed0.5 only, not every fixed mixing rate.')
    write(out/'stored_review.json',report);print(json.dumps({k:v for k,v in report.items() if k!='comparisons'},ensure_ascii=False))

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='review':review()
    else:run()
