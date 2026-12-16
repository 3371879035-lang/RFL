"""One fresh paired interaction matrix, frozen parameters and unchanged worlds."""
from concurrent.futures import ProcessPoolExecutor,as_completed
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import time
import numpy as np
import torch
from program_canonical import CombinationProgram,CombinationMemory,Config,previous,weight_hash,save_model,load_model

HERE=Path(__file__).resolve().parent
legacy=previous.previous.previous.previous.previous.previous.previous.previous
spec=importlib.util.spec_from_file_location('unchanged_v238_worlds',HERE.parent/'transfer_credit_program_v238'/'tasks.py')
tasks=importlib.util.module_from_spec(spec); spec.loader.exec_module(tasks)
WINDOWS={'first32':(0,32),'middle32':(32,64),'post_early32':(64,96),'last32':(96,128),'all':(0,128)}


def write(path,value):
    with Path(path).open('x',encoding='utf-8',newline='\n') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False); f.write('\n')


def worker(task_index,task,seed,contract,output):
    torch.set_num_threads(contract['torch_threads_per_worker'])
    folder=Path(output)/f'{task}_{seed}'; folder.mkdir()
    results=[]
    for variant in contract['variants']:
        config=Config(**contract['model'])
        args=dict(**contract['adaptation'],shared_strength=contract['shared_strength'],reference_index=contract['reference_index'])
        if variant=='v235_age':
            net=legacy.AdaptiveWrittenNet(config,**contract['adaptation'])
            memory=legacy.AdaptiveMemory(net); mode='age_only'
        elif variant=='v241_outcome':
            net=previous.previous.previous.previous.JointContextProgram(config,**args)
            memory=previous.previous.previous.previous.JointMemory(net); mode='joint_prior_outcome'
        elif variant=='v244_path':
            net=previous.TrajectoryProgram(config,**args)
            memory=previous.TrajectoryMemory(net); mode='episode_path'
        else:
            net=CombinationProgram(config,**args); memory=CombinationMemory(net); mode='episode_path'
        before=weight_hash(net)
        world=tasks.World(task,seed,contract['episodes_per_run'])
        rng=np.random.default_rng(contract['action_rng_base']+seed+1000*task_index)
        episodes,errors,allocations=[],[],[]; start=time.monotonic()
        with gzip.open(folder/f'{variant}.jsonl.gz','xt',encoding='utf-8',compresslevel=2) as raw:
            for ep in range(contract['episodes_per_run']):
                x,goal=world.reset(ep)
                context=float(x[0]); step,done,score=0,False,0.
                while not done:
                    p=net(x,goal,memory,mode)
                    probabilities=p['probabilities'].numpy().astype(np.float64); probabilities/=probabilities.sum()
                    draw=float(rng.random()); action=int(np.searchsorted(np.cumsum(probabilities),draw,side='right'))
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
                                    joint_mean=p['joint_prediction'][:,action].tolist(),score=memory.last_score,
                                    profile_before=p['profile'][action].tolist())
                        allocations.append((ep,p['allocation'][action].numpy()))
                        detail['outcome_score']=memory.last_outcome_score
                        detail['score_used']='outcome_for_scope'
                        detail['time_score_used']={'v241_outcome':'outcome','v244_path':'completed_path','v245_combination':'completed_path','v245_canonical':'completed_path'}[variant]
                        if variant!='v241_outcome': detail['mean_score']=memory.last_mean_score
                        if variant in ('v244_path','v245_combination','v245_canonical'):
                            detail['trajectory_before']=dict(episodes=p['completed_episodes_before'],rows=p['credit_rows_before'])
                            detail['trajectory_after']=dict(episodes=len(memory.episode_credits),rows=len(memory.credit_indices))
                            detail['episode_credit']=memory.last_episode_credit
                        detail['temporal_allocation']=p['allocation'].reshape(
                            config.actions,len(net.masks),len(net.time_constants)).sum(-2).tolist()
                    mse=float(np.mean((p['outcome_mean'][action].numpy()-facts)**2)); errors.append((ep,mse))
                    row=dict(episode=ep,step=step,event=memory.rows[-1],goal=goal.tolist(),q=p['q'].tolist(),
                             policy=probabilities.tolist(),draw=draw,score=score,
                             outcome_mean=p['outcome_mean'][action].tolist(),unknown_mass=p['unknown_mass'].tolist(),
                             detail=detail,memory_events_after=len(memory),parameter_updates=0)
                    raw.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
                    x=nxt; step+=1
                episodes.append(dict(episode=ep,success=float(score),steps=step,context_group=context))
        after=weight_hash(net); assert before==after
        result=dict(task=task,seed=seed,variant=variant,episodes=episodes,actual_actions=len(memory),
                    parameters=sum(p.numel() for p in net.parameters()),experts=net.experts,weights_before=before,weights_after=after,
                    parameter_updates=0,wall_seconds=time.monotonic()-start,prediction_mse={})
        for name,(lo,hi) in WINDOWS.items():
            result[name]=float(np.mean([r['success'] for r in episodes[lo:hi]]))
            result['prediction_mse'][name]=float(np.mean([value for ep,value in errors if lo<=ep<hi]))
        result['allocation']={name:np.mean([value for ep,value in allocations if lo<=ep<hi],axis=0).tolist()
                              for name,(lo,hi) in WINDOWS.items()}
        if task=='localized_reversal':
            result['context_split_after_change']={str(sign):float(np.mean([
                r['success'] for r in episodes if r['episode']>=64 and (r['context_group']>0)==sign])) for sign in (False,True)}
        write(folder/f'{variant}.json',result); results.append(result)
    return results


def main():
    torch.set_num_threads(1)
    contract=json.loads((HERE/'contract_canonical.json').read_text(encoding='utf-8'))
    output=HERE/contract['run_directory']; output.mkdir()
    paths=[HERE/name for name in ('program.py','run.py','MATH.md','contract.json','test_program.py','review.py','arithmetic.py',
        'dissect.py','diagnosis_contract.json','diagnosis.json','program_canonical.py','contract_canonical.json',
        'run_canonical.py','review_canonical.py','test_canonical.py','canonical_notes.md','count_mismatch_all.json')]
    old_pins=json.loads((HERE/'run1/inputs.json').read_text(encoding='utf-8'))
    assert old_pins=={name:hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in old_pins}
    paths += [Path(name) for name in old_pins]
    paths=list(dict.fromkeys(paths))
    pins={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}; write(output/'inputs.json',pins)
    net=CombinationProgram(Config(**contract['model']),**contract['adaptation'],shared_strength=contract['shared_strength'],
                            reference_index=contract['reference_index'])
    save_model(net,output/'initial_program.pt')
    assert weight_hash(net)==weight_hash(load_model(output/'initial_program.pt'))
    write(output/'model.json',dict(parameters=sum(p.numel() for p in net.parameters()),
        nonzero_parameters=sum(int(torch.count_nonzero(p)) for p in net.parameters()),
        weights_sha256=weight_hash(net),scopes=len(net.masks),experts=net.experts,reload_identical=True,parameter_updates=0))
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
            entry={name:float(np.mean([r[name] for r in rows])) for name in (*WINDOWS,'wall_seconds')}
            entry['per_seed']={str(r['seed']):{name:r[name] for name in WINDOWS} for r in rows}
            if task=='localized_reversal':
                entry['context_split_after_change']={k:float(np.mean([r['context_split_after_change'][k] for r in rows])) for k in ('False','True')}
            summary[task][variant]=entry
    elapsed=time.monotonic()-start
    write(output/'result.json',dict(summary=summary,runs=len(results),actual_actions=sum(r['actual_actions'] for r in results),
        actual_episodes=sum(len(r['episodes']) for r in results),parameter_updates=0,inputs_unchanged=True,elapsed_seconds=elapsed))
    print(json.dumps(dict(runs=len(results),actual_actions=sum(r['actual_actions'] for r in results),elapsed_seconds=elapsed)),flush=True)


if __name__=='__main__': main()
