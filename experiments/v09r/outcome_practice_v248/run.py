from concurrent.futures import ProcessPoolExecutor,as_completed
import gzip,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from program import (OutcomeValueNet,OutcomeMemory,ThreeWayRouter,ThreeWayMemory,previous,
                     execution_policy,weight_hash,save_net,load_net)

HERE=Path(__file__).resolve().parent
tasks=previous.load_module('v248_unchanged_worlds',HERE.parent/'transfer_credit_program_v238/tasks.py')
WINDOWS={'first32':(0,32),'middle32':(32,64),'post_early32':(64,96),'last32':(96,128),'all':(0,128)}

def write(path,value):
    with Path(path).open('x',encoding='utf-8') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)

def worker(ti,task,seed,c,output):
    torch.set_num_threads(1);folder=Path(output)/f'{task}_{seed}';folder.mkdir();runs=[]
    for variant in c['variants']:
        only=variant=='outcome_only';has_value=only or variant.startswith('v248')
        if only:backbone=memory=mode=None
        else:backbone,memory,mode=previous.make_backbone(variant,c)
        value_net=OutcomeValueNet() if has_value else None
        value_memory=OutcomeMemory(value_net) if has_value else None
        if variant=='v247_practice':router=previous.PracticeRouter();trials=previous.TrialMemory(router)
        elif variant=='v248_practice':router=ThreeWayRouter();trials=ThreeWayMemory(router)
        else:router=trials=None
        modules={'backbone':backbone,'outcome':value_net,'router':router}
        before={k:weight_hash(n) for k,n in modules.items() if n is not None}
        world=tasks.World(task,seed,128)
        arng=np.random.default_rng(c['action_rng_base']+seed+1000*ti)
        rrng=np.random.default_rng(c['router_rng_base']+seed+1000*ti)
        vrng=np.random.default_rng(c['outcome_rng_base']+seed+1000*ti)
        episodes=[];events=0;value_queries=0;started=time.monotonic()
        with gzip.open(folder/f'{variant}.jsonl.gz','xt',encoding='utf-8',compresslevel=2) as raw:
            for ep in range(128):
                x,goal=world.reset(ep);step=0;done=False
                while not done:
                    p=None if only else backbone(x,goal,memory,mode)
                    start_trial=None;end_trial=None;selection_draw=None;value_record=None
                    if step==0:
                        if router is not None:
                            profile=router.profile(p,goal);post=router(profile,trials)
                            samples=rrng.beta(post['alpha'].numpy().astype(float),post['beta'].numpy().astype(float))
                            head=int(np.argmax(samples))
                            start_trial=dict(profile=profile.tolist(),alpha=post['alpha'].tolist(),beta=post['beta'].tolist(),
                                samples=samples.tolist(),head=head,memory_trials=len(trials.rows))
                        elif variant=='v248_uniform':head=int(rrng.integers(3));selection_draw=head
                        elif only:head=2
                        else:head=0
                    if head==2:
                        post=value_net(x,goal,value_memory)
                        samples=vrng.beta(post['alpha'].numpy().astype(float),post['beta'].numpy().astype(float))
                        preferred=int(np.argmax(samples));policy=np.eye(3)[preferred]
                        value_record={k:(v.tolist() if torch.is_tensor(v) else v) for k,v in post.items()}
                        value_record.update(samples=samples.tolist(),chosen_action=preferred,query_index=value_queries)
                        value_queries+=1
                    else:policy=execution_policy(p,head).numpy().astype(float)
                    policy=policy/policy.sum();draw=float(arng.random())
                    action=int(np.searchsorted(np.cumsum(policy),draw,side='right'))
                    nxt,facts,done,score=world.step(action)
                    event=dict(id=f'{task}/{seed}/{variant}/{ep}/{step}',source=x.tolist(),action=action,
                               feedback=facts.tolist(),next=nxt.tolist(),terminal=bool(done))
                    if memory is not None:memory.observe(event['id'],x,action,facts,nxt,done,p)
                    projection=value_memory.observe(event) if has_value else None
                    if router is not None and done:end_trial=trials.observe(f'{task}/{seed}/{variant}/trial/{ep}',profile,head,float(score))
                    events+=1
                    row=dict(episode=ep,step=step,event=event,goal=goal.tolist(),
                        q=p['q'].tolist() if p is not None else value_record['mean'],
                        q_kind='backbone_planning' if p is not None else 'actual_trajectory_mean',
                        original_policy=p['probabilities'].tolist() if p is not None else None,
                        policy=policy.tolist(),draw=draw,head=head,score=score,trial_start=start_trial,
                        trial_end=end_trial,uniform_selection=selection_draw,value_record=value_record,projection=projection,
                        memory_events_after=events,parameter_updates=0)
                    raw.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
                    x=nxt;step+=1
                episodes.append(dict(episode=ep,success=float(score),head=head,steps=step))
        after={k:weight_hash(n) for k,n in modules.items() if n is not None};assert before==after
        result=dict(task=task,seed=seed,variant=variant,episodes=episodes,actual_actions=events,
            parameters={k:sum(p.numel() for p in n.parameters()) for k,n in modules.items() if n is not None},
            weights_before=before,weights_after=after,parameter_updates=0,
            value_queries=value_queries,completed_value_episodes=len(value_memory.episodes) if has_value else 0,
            actual_router_trials=len(trials.rows) if trials is not None else 0,wall_seconds=time.monotonic()-started)
        for w,(lo,hi) in WINDOWS.items():result[w]=float(np.mean([e['success'] for e in episodes[lo:hi]]))
        result['head_fraction']={w:[float(np.mean([e['head']==h for e in episodes[lo:hi]])) for h in range(3)] for w,(lo,hi) in WINDOWS.items()}
        write(folder/f'{variant}.json',result);runs.append(result)
    return runs

def main():
    torch.set_num_threads(1);c=json.loads((HERE/'contract.json').read_text(encoding='utf-8'))
    out=HERE/c['run_directory'];out.mkdir()
    pins=json.loads((HERE.parent/'practice_policy_v247/run1/inputs.json').read_text(encoding='utf-8'))
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in pins.items())
    for name in ['program.py','run.py','review.py','arithmetic.py','test_program.py','MATH.md','contract.json','diagnosis.json']:
        p=HERE/name;pins[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
    write(out/'inputs.json',pins)
    net=OutcomeValueNet();save_net(net,out/'outcome_net.pt');assert weight_hash(net)==weight_hash(load_net(out/'outcome_net.pt'))
    router=ThreeWayRouter()
    with (out/'router3.pt').open('xb') as f:torch.save(dict(state_dict=router.state_dict()),f)
    write(out/'models.json',dict(outcome_parameters=sum(p.numel() for p in net.parameters()),
        outcome_nonzero=sum(int(torch.count_nonzero(p)) for p in net.parameters()),outcome_hash=weight_hash(net),
        router_parameters=sum(p.numel() for p in router.parameters()),router_hash=weight_hash(router),parameter_updates=0))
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
            rs=[r for r in runs if r['task']==task and r['variant']==variant]
            summary[task][variant]={w:float(np.mean([r[w] for r in rs])) for w in (*WINDOWS,'wall_seconds')}
            summary[task][variant]['head_fraction']={w:np.mean([r['head_fraction'][w] for r in rs],axis=0).tolist() for w in WINDOWS}
            summary[task][variant]['per_seed']={str(r['seed']):{w:r[w] for w in WINDOWS} for r in rs}
    result=dict(summary=summary,runs=len(runs),actual_episodes=sum(len(r['episodes']) for r in runs),actual_actions=sum(r['actual_actions'] for r in runs),
        value_queries=sum(r['value_queries'] for r in runs),completed_value_episodes=sum(r['completed_value_episodes'] for r in runs),
        actual_router_trials=sum(r['actual_router_trials'] for r in runs),elapsed_seconds=time.monotonic()-started,inputs_unchanged=True,parameter_updates=0)
    write(out/'result.json',result);print(json.dumps({k:v for k,v in result.items() if k!='summary'}),flush=True)

if __name__=='__main__':main()
