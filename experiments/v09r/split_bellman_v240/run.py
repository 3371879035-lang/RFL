"""Fresh paired real-interaction matrix; no parameter optimizer."""
from concurrent.futures import ProcessPoolExecutor,as_completed
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import time

import numpy as np
import torch
from program import SplitProgram,SplitMemory,Config,previous,projection,weight_hash,save_model,load_model

HERE=Path(__file__).resolve().parent
V236=HERE.parent/'conditional_transition_program_v236'
V235=HERE.parent/'adaptive_weight_program_v235'
legacy=previous.previous.previous.previous
spec=importlib.util.spec_from_file_location('unchanged_v238_worlds',HERE.parent/'transfer_credit_program_v238'/'tasks.py')
tasks=importlib.util.module_from_spec(spec); spec.loader.exec_module(tasks)


def write(path,value):
    with Path(path).open('x',encoding='utf-8',newline='\n') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False); f.write('\n')


def worker(task_index,task,seed,contract,output):
    torch.set_num_threads(1)
    folder=Path(output)/f'{task}_{seed}'; folder.mkdir()
    results=[]
    for variant in contract['variants']:
        config=Config(**contract['model'])
        if variant=='v235_age':
            net=legacy.AdaptiveWrittenNet(config,**contract['adaptation'])
            memory=legacy.AdaptiveMemory(net); mode='age_only'
        elif variant=='v238_joint':
            net=previous.TransferProgram(config,**contract['adaptation'],shared_strength=contract['shared_strength'],
                                         reference_index=contract['reference_index'])
            memory=previous.TransferMemory(net); mode='profile_transfer'
        elif variant in ('v239_outcome','v239_task'):
            mode='outcome_score' if variant=='v239_outcome' else 'task_score'
            net=projection.ConsequenceProgram(config,**contract['adaptation'],shared_strength=contract['shared_strength'],
                                               reference_index=contract['reference_index'])
            memory=projection.ConsequenceMemory(net,mode)
        else:
            net=SplitProgram(config,**contract['adaptation'],shared_strength=contract['shared_strength'],
                             reference_index=contract['reference_index'])
            memory=SplitMemory(net); mode=variant
        before=weight_hash(net)
        world=tasks.World(task,seed,contract['episodes_per_run'])
        rng=np.random.default_rng(930000+seed+1000*task_index)
        episodes,errors,allocations=[],[],[]
        start=time.monotonic()
        with gzip.open(folder/f'{variant}.jsonl.gz','xt',encoding='utf-8',compresslevel=2) as raw:
            for ep in range(contract['episodes_per_run']):
                x,goal=world.reset(ep)
                context=float(x[0]); step,done,score=0,False,0.
                while not done:
                    p=net(x,goal,memory,mode)
                    probabilities=p['probabilities'].numpy().astype(np.float64)
                    probabilities/=probabilities.sum()
                    draw=float(rng.random())
                    action=int(np.searchsorted(np.cumsum(probabilities),draw,side='right'))
                    nxt,facts,done,score=world.step(action)
                    event_id=f'{task}/{seed}/{variant}/{ep}/{step}'
                    memory.observe(event_id,x,action,facts,nxt,done,p)
                    if variant=='v235_age':
                        detail=dict(allocation=p['allocation'].tolist(),loss_before=p['loss_state'].tolist(),
                                    expert_mean=p['expert_mean'][:,action].tolist())
                        allocations.append((ep,p['allocation'].numpy()))
                    else:
                        detail=dict(allocation=p['allocation'].tolist(),loss_before=p['loss_state'].tolist(),
                                    scope_multiplicity=p['scope_multiplicity'].tolist(),
                                    joint_mean=p['joint_prediction'][:,action].tolist(),score=memory.last_score)
                        allocations.append((ep,p['allocation'][action].numpy()))
                        detail['profile_before']=p['profile'][action].tolist()
                        if variant in ('v239_outcome','v239_task'):
                            detail['scores']=memory.last_scores
                            detail['task_mean']=p['task_prediction'][:,action].tolist()
                            detail['score_used']='outcome' if mode=='outcome_score' else 'task'
                        elif variant in ('split_joint','split_live'):
                            detail['scores']=memory.last_scores
                            detail['allocation_continuation']=p['allocation_continuation'].tolist()
                            detail['loss_continuation']=p['loss_continuation'].tolist()
                    mse=float(np.mean((p['outcome_mean'][action].numpy()-facts)**2))
                    errors.append((ep,mse))
                    row=dict(episode=ep,step=step,event=memory.rows[-1],goal=goal.tolist(),q=p['q'].tolist(),
                             policy=probabilities.tolist(),draw=draw,score=score,
                             outcome_mean=p['outcome_mean'][action].tolist(),unknown_mass=p['unknown_mass'].tolist(),
                             detail=detail,memory_events_after=len(memory),parameter_updates=0)
                    raw.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
                    x=nxt; step+=1
                episodes.append(dict(episode=ep,success=float(score),steps=step,context_group=context))
        after=weight_hash(net); assert before==after
        windows={'first32':(0,32),'middle32':(32,64),'post_early32':(64,96),'last32':(96,128),'all':(0,128)}
        result=dict(task=task,seed=seed,variant=variant,episodes=episodes,actual_actions=len(memory),
                    parameters=sum(p.numel() for p in net.parameters()),weights_before=before,weights_after=after,
                    parameter_updates=0,wall_seconds=time.monotonic()-start)
        result['prediction_mse']={}
        for name,(lo,hi) in windows.items():
            result[name]=float(np.mean([r['success'] for r in episodes[lo:hi]]))
            result['prediction_mse'][name]=float(np.mean([value for ep,value in errors if lo<=ep<hi]))
        result['allocation']={name:np.mean([value for ep,value in allocations if lo<=ep<hi],axis=0).tolist()
                              for name,(lo,hi) in windows.items()}
        if task=='localized_reversal':
            result['context_split_after_change']={str(sign):float(np.mean([
                r['success'] for r in episodes if r['episode']>=64 and (r['context_group']>0)==sign])) for sign in (False,True)}
        write(folder/f'{variant}.json',result); results.append(result)
    return results


def main():
    torch.set_num_threads(1)
    contract=json.loads((HERE/'contract.json').read_text(encoding='utf-8'))
    output=HERE/contract['run_directory']; output.mkdir()
    paths=[HERE/name for name in ('program.py','run.py','MATH.md','contract.json','test_program.py','review.py','arithmetic.py')]
    paths += [HERE.parent/'consequence_score_v239'/'arithmetic.py',HERE.parent/'consequence_score_v239'/'program.py',HERE.parent/'transfer_credit_program_v238'/'program.py',HERE.parent/'transfer_credit_program_v238'/'tasks.py',HERE.parent/'shared_reliability_program_v237'/'program.py',V236/'program.py',V235/'adaptive.py',V235/'tasks.py',
              HERE.parent/'weight_program_core_v234'/'network.py',HERE.parent/'weight_program_core_v234'/'run.py']
    pins={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}; write(output/'inputs.json',pins)
    net=SplitProgram(Config(**contract['model']),**contract['adaptation'],shared_strength=contract['shared_strength'],
                        reference_index=contract['reference_index'])
    save_model(net,output/'initial_program.pt')
    assert weight_hash(net)==weight_hash(load_model(output/'initial_program.pt'))
    write(output/'model.json',dict(parameters=sum(p.numel() for p in net.parameters()),
                                  nonzero_parameters=sum(int(torch.count_nonzero(p)) for p in net.parameters()),
                                  weights_sha256=weight_hash(net),reload_identical=True,parameter_updates=0))
    results=[]; start=time.monotonic()
    with ProcessPoolExecutor(max_workers=contract['workers']) as pool:
        futures=[pool.submit(worker,i,task,seed,contract,str(output))
                 for i,task in enumerate(contract['tasks']) for seed in contract['seeds']]
        for index,future in enumerate(as_completed(futures),1):
            results.extend(future.result())
            if index%8==0: print(f'Completed {index}/{len(futures)}; seconds={time.monotonic()-start:.1f}',flush=True)
    results.sort(key=lambda r:(r['task'],r['seed'],r['variant']))
    assert sum(r['actual_actions'] for r in results)==contract['actual_action_budget']
    assert sum(len(r['episodes']) for r in results)==contract['actual_episode_budget']
    assert pins=={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    summary={}
    for task in contract['tasks']:
        summary[task]={}
        for variant in contract['variants']:
            rows=[r for r in results if r['task']==task and r['variant']==variant]
            entry={name:float(np.mean([r[name] for r in rows])) for name in ('first32','middle32','post_early32','last32','all','wall_seconds')}
            entry['per_seed']={str(r['seed']):{name:r[name] for name in ('first32','middle32','post_early32','last32','all')} for r in rows}
            if task=='localized_reversal':
                entry['context_split_after_change']={k:float(np.mean([r['context_split_after_change'][k] for r in rows])) for k in ('False','True')}
            summary[task][variant]=entry
    elapsed=time.monotonic()-start
    write(output/'result.json',dict(summary=summary,runs=len(results),actual_actions=sum(r['actual_actions'] for r in results),
                                   actual_episodes=sum(len(r['episodes']) for r in results),parameter_updates=0,
                                   inputs_unchanged=True,elapsed_seconds=elapsed))
    print(json.dumps(dict(runs=len(results),actual_actions=sum(r['actual_actions'] for r in results),elapsed_seconds=elapsed)),flush=True)


if __name__=='__main__':
    main()
