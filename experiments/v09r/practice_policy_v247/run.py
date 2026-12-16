from concurrent.futures import ProcessPoolExecutor,as_completed
import gzip,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from program import (PracticeRouter,TrialMemory,make_backbone,execution_policy,
                     weight_hash,save_router,load_router,load_module)

HERE=Path(__file__).resolve().parent
tasks=load_module('v247_unchanged_task_worlds',HERE.parent/'transfer_credit_program_v238/tasks.py')
WINDOWS={'first32':(0,32),'middle32':(32,64),'post_early32':(64,96),'last32':(96,128),'all':(0,128)}

def write(path,value):
    with Path(path).open('x',encoding='utf-8') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)


def worker(ti,task,seed,c,output):
    torch.set_num_threads(c['torch_threads_per_worker'])
    folder=Path(output)/f'{task}_{seed}';folder.mkdir();runs=[]
    for variant in c['variants']:
        net,memory,mode=make_backbone(variant,c)
        practice=variant.endswith('practice')
        router=PracticeRouter() if practice else None
        trials=TrialMemory(router) if practice else None
        before=weight_hash(net);router_before=weight_hash(router) if practice else None
        world=tasks.World(task,seed,c['episodes_per_run'])
        actions_rng=np.random.default_rng(c['action_rng_base']+seed+1000*ti)
        router_rng=np.random.default_rng(c['router_rng_base']+seed+1000*ti)
        episodes=[];started=time.monotonic()
        with gzip.open(folder/f'{variant}.jsonl.gz','xt',encoding='utf-8',compresslevel=2) as raw:
            for ep in range(c['episodes_per_run']):
                x,goal=world.reset(ep);p=net(x,goal,memory,mode)
                start_trial=None;end_trial=None
                if practice:
                    profile=router.profile(p,goal);post=router(profile,trials)
                    samples=router_rng.beta(post['alpha'].numpy().astype(float),post['beta'].numpy().astype(float))
                    head=int(np.argmax(samples))
                    start_trial=dict(profile=profile.tolist(),alpha=post['alpha'].tolist(),beta=post['beta'].tolist(),
                        samples=samples.tolist(),head=head,memory_trials=len(trials.rows))
                else:head=1 if variant.endswith('greedy') else 0
                done=False;step=0
                while not done:
                    policy=execution_policy(p,head).numpy().astype(float);policy/=policy.sum()
                    draw=float(actions_rng.random());action=int(np.searchsorted(np.cumsum(policy),draw,side='right'))
                    nxt,facts,done,score=world.step(action)
                    memory.observe(f'{task}/{seed}/{variant}/{ep}/{step}',x,action,facts,nxt,done,p)
                    if practice and done:
                        end_trial=trials.observe(f'{task}/{seed}/{variant}/trial/{ep}',profile,head,float(score))
                    row=dict(episode=ep,step=step,event=memory.rows[-1],goal=goal.tolist(),q=p['q'].tolist(),
                        original_policy=p['probabilities'].tolist(),policy=policy.tolist(),draw=draw,
                        head=head,score=score,trial_start=start_trial if step==0 else None,
                        trial_end=end_trial,memory_events_after=len(memory),parameter_updates=0)
                    raw.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
                    x=nxt;step+=1
                    if not done:p=net(x,goal,memory,mode)
                episodes.append(dict(episode=ep,success=float(score),head=head,steps=step))
        after=weight_hash(net);router_after=weight_hash(router) if practice else None
        assert before==after and router_before==router_after
        result=dict(task=task,seed=seed,variant=variant,episodes=episodes,actual_actions=len(memory),
            backbone_parameters=sum(p.numel() for p in net.parameters()),
            router_parameters=sum(p.numel() for p in router.parameters()) if practice else 0,
            weights_before=before,weights_after=after,router_weights_before=router_before,router_weights_after=router_after,
            actual_router_trials=len(trials.rows) if practice else 0,parameter_updates=0,wall_seconds=time.monotonic()-started)
        for w,(lo,hi) in WINDOWS.items():
            result[w]=float(np.mean([e['success'] for e in episodes[lo:hi]]))
        result['greedy_head_fraction']={w:float(np.mean([e['head'] for e in episodes[lo:hi]])) for w,(lo,hi) in WINDOWS.items()}
        write(folder/f'{variant}.json',result);runs.append(result)
    return runs


def main():
    torch.set_num_threads(1)
    c=json.loads((HERE/'contract.json').read_text(encoding='utf-8'))
    out=HERE/c['run_directory'];out.mkdir()
    oldpins=json.loads((HERE.parent/'goal_value_credit_v246/run1/inputs.json').read_text(encoding='utf-8'))
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in oldpins.items())
    pins=dict(oldpins)
    for name in ['program.py','run.py','test_program.py','analyze.py','MATH.md','contract.json','diagnosis.json']:
        p=HERE/name;pins[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
    write(out/'inputs.json',pins)
    router=PracticeRouter();save_router(router,out/'router.pt')
    assert weight_hash(router)==weight_hash(load_router(out/'router.pt'))
    write(out/'model.json',dict(router_parameters=sum(p.numel() for p in router.parameters()),
        router_nonzero=sum(int(torch.count_nonzero(p)) for p in router.parameters()),router_hash=weight_hash(router),parameter_updates=0))
    runs=[];started=time.monotonic()
    with ProcessPoolExecutor(max_workers=c['workers']) as pool:
        fs=[pool.submit(worker,ti,t,s,c,str(out)) for ti,t in enumerate(c['tasks']) for s in c['seeds']]
        for i,f in enumerate(as_completed(fs),1):
            runs.extend(f.result())
            if i%8==0:print(f'Completed {i}/{len(fs)}, seconds={time.monotonic()-started:.1f}',flush=True)
    assert sum(len(r['episodes']) for r in runs)==c['actual_episode_budget']
    assert sum(r['actual_actions'] for r in runs)==c['actual_action_budget']
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in pins.items())
    summary={}
    for task in c['tasks']:
        summary[task]={}
        for variant in c['variants']:
            rows=[r for r in runs if r['task']==task and r['variant']==variant]
            summary[task][variant]={w:float(np.mean([r[w] for r in rows])) for w in (*WINDOWS,'wall_seconds')}
            summary[task][variant]['greedy_head_fraction']={w:float(np.mean([r['greedy_head_fraction'][w] for r in rows])) for w in WINDOWS}
            summary[task][variant]['per_seed']={str(r['seed']):{w:r[w] for w in WINDOWS} for r in rows}
    result=dict(summary=summary,runs=len(runs),actual_episodes=sum(len(r['episodes']) for r in runs),
        actual_actions=sum(r['actual_actions'] for r in runs),actual_router_trials=sum(r['actual_router_trials'] for r in runs),
        elapsed_seconds=time.monotonic()-started,inputs_unchanged=True,parameter_updates=0)
    write(out/'result.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='summary'}),flush=True)

if __name__=='__main__':main()
