"""One fresh finite matrix. No optimizer or parameter training."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import hashlib
import json
from pathlib import Path
import time
import traceback

import numpy as np
import torch
from adaptive import AdaptiveMemory, AdaptiveWrittenNet, Config, baseline, load_model, save_model, weight_hash
from tasks import World

HERE = Path(__file__).resolve().parent
OLD = HERE.parent/'weight_program_core_v234'


def write(path, value):
    with Path(path).open('x', encoding='utf-8', newline='\n') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def worker(task_index, task, seed, contract, output):
    torch.set_num_threads(1)
    directory = Path(output)/f'{task}_{seed}'
    directory.mkdir()
    results = []
    for variant in contract['variants']:
        c = Config(**contract['model'])
        if variant == 'v234':
            net = baseline.WrittenFeedbackNet(c)
            memory = baseline.EventMemory(net)
        else:
            net = AdaptiveWrittenNet(c, **contract['adaptation'])
            memory = AdaptiveMemory(net)
        before = weight_hash(net)
        world = World(task, seed, contract['episodes_per_run'])
        rng = np.random.default_rng(910000+seed+1000*task_index)
        episodes = []
        allocations, scope_allocations = [], []
        errors, event_count = [], 0
        start = time.monotonic()
        with gzip.open(directory/f'{variant}.jsonl.gz', 'xt', encoding='utf-8', compresslevel=2) as raw:
            for ep in range(contract['episodes_per_run']):
                x, goal = world.reset(ep)
                context_group = float(x[0])
                done, step, score = False, 0, 0.
                while not done:
                    prediction = net(x, goal, memory) if variant == 'v234' else net(x, goal, memory, variant)
                    p = prediction['probabilities'].numpy().astype(np.float64)
                    p /= p.sum()
                    draw = float(rng.random())
                    action = int(np.searchsorted(np.cumsum(p), draw, side='right'))
                    nxt, facts, done, score = world.step(action)
                    event_id = f'{task}/{seed}/{variant}/{ep}/{step}'
                    if variant == 'v234':
                        memory.observe(event_id, x, action, facts, nxt, done)
                        allocation = selected_means = loss_state = None
                    else:
                        allocation = prediction['allocation'].tolist()
                        selected_means = prediction['expert_mean'][:, action].tolist()
                        loss_state = prediction['loss_state'].tolist()
                        age_mass = [float(prediction['allocation'][net.expert_age == i].sum()) for i in range(len(net.time_constants))]
                        scope_mass = [float(prediction['allocation'][net.expert_scope == i].sum()) for i in range(len(net.scope_names))]
                        allocations.append(dict(episode=ep, mass=age_mass))
                        scope_allocations.append(dict(episode=ep, mass=scope_mass))
                        memory.observe(event_id, x, action, facts, nxt, done, prediction)
                    err = float(np.mean((prediction['outcome_mean'][action].numpy()-facts)**2))
                    errors.append(dict(episode=ep, mse=err))
                    record = dict(episode=ep, step=step, goal=goal.tolist(), event=memory.rows[-1],
                                  q=prediction['q'].tolist(), policy=p.tolist(), draw=draw, score=score,
                                  outcome_mean=prediction['outcome_mean'][action].tolist(),
                                  expert_selected_mean=selected_means, allocation=allocation, loss_state_before=loss_state,
                                  unknown_mass=prediction['unknown_mass'].tolist(), references=prediction['references'],
                                  memory_events_after=len(memory), parameter_updates=0)
                    raw.write(json.dumps(record, separators=(',', ':'), allow_nan=False)+'\n')
                    event_count += 1
                    step += 1
                    x = nxt
                episodes.append(dict(episode=ep, success=score, steps=step, context_group=context_group))
        scores = [row['success'] for row in episodes]
        windows = {'first32':(0,32), 'middle32':(32,64), 'post_early32':(64,96), 'last32':(96,128), 'all':(0,128)}
        result = dict(task=task, seed=seed, variant=variant, episodes=episodes,
                      actual_actions=event_count, memory_events=len(memory),
                      weights_before=before, weights_after=weight_hash(net), parameter_updates=0,
                      wall_seconds=time.monotonic()-start)
        assert result['weights_before'] == result['weights_after']
        for label, (lo, hi) in windows.items():
            result[label] = float(np.mean(scores[lo:hi]))
        result['prediction_mse'] = {label:float(np.mean([r['mse'] for r in errors if lo <= r['episode'] < hi])) for label,(lo,hi) in windows.items()}
        if variant != 'v234':
            result['age_allocation'] = {label:np.mean([r['mass'] for r in allocations if lo <= r['episode'] < hi], axis=0).tolist() for label,(lo,hi) in windows.items()}
            result['scope_allocation'] = {label:np.mean([r['mass'] for r in scope_allocations if lo <= r['episode'] < hi], axis=0).tolist() for label,(lo,hi) in windows.items()}
            result['final_error_state'] = memory.losses.tolist()
        result['context_split_after_change'] = {str(sign):float(np.mean([r['success'] for r in episodes if r['episode'] >= 64 and (r['context_group'] > 0) == sign]))
                                                for sign in (False, True)} if task == 'localized_reversal' else None
        write(directory/f'{variant}.json', result)
        results.append(result)
    return results


def main():
    torch.set_num_threads(1)
    contract = json.loads((HERE/'contract.json').read_text(encoding='utf-8'))
    output = HERE/contract['run_directory']
    output.mkdir()
    sources = [HERE/name for name in ('adaptive.py','tasks.py','run.py','test_program.py','MATH.md','contract.json')]+[OLD/'network.py', OLD/'run.py']
    pins = {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    write(output/'inputs.json', pins)
    net = AdaptiveWrittenNet(Config(**contract['model']), **contract['adaptation'])
    save_model(net, output/'initial_program.pt')
    assert weight_hash(net) == weight_hash(load_model(output/'initial_program.pt'))
    write(output/'model.json', dict(parameters=sum(p.numel() for p in net.parameters()),
                                   nonzero_parameters=sum(int(torch.count_nonzero(p)) for p in net.parameters()),
                                   experts=net.experts, scope_names=net.scope_names, time_constants=net.time_constants,
                                   expert_scope=net.expert_scope.tolist(), expert_age=net.expert_age.tolist(),
                                   weights_sha256=weight_hash(net), reload_identical=True, parameter_updates=0))
    start = time.monotonic()
    results = []
    try:
        with ProcessPoolExecutor(max_workers=contract['workers']) as pool:
            futures = [pool.submit(worker, ti, task, seed, contract, str(output))
                       for ti,task in enumerate(contract['tasks']) for seed in contract['seeds']]
            for index, future in enumerate(as_completed(futures), 1):
                results.extend(future.result())
                if index % 8 == 0:
                    print(f'Completed {index}/{len(futures)} task/seed jobs', flush=True)
        results.sort(key=lambda r:(r['task'],r['seed'],r['variant']))
        actions = sum(r['actual_actions'] for r in results)
        episodes = sum(len(r['episodes']) for r in results)
        assert actions == contract['actual_action_budget']
        assert episodes == contract['actual_episode_budget']
        assert pins == {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
        summary = {}
        for task in contract['tasks']:
            summary[task] = {}
            for variant in contract['variants']:
                rows = [r for r in results if r['task'] == task and r['variant'] == variant]
                entry = {label:float(np.mean([r[label] for r in rows])) for label in ('first32','middle32','post_early32','last32','all')}
                entry['prediction_mse'] = {label:float(np.mean([r['prediction_mse'][label] for r in rows])) for label in ('first32','middle32','post_early32','last32','all')}
                entry['post_early32_per_seed'] = [r['post_early32'] for r in rows]
                entry['last32_per_seed'] = [r['last32'] for r in rows]
                if variant != 'v234':
                    for field in ('age_allocation','scope_allocation'):
                        entry[field] = {label:np.mean([r[field][label] for r in rows], axis=0).tolist() for label in ('first32','middle32','post_early32','last32','all')}
                if task == 'localized_reversal':
                    entry['context_split_after_change'] = {k:float(np.mean([r['context_split_after_change'][k] for r in rows])) for k in ('False','True')}
                summary[task][variant] = entry
        write(output/'result.json', dict(summary=summary, runs=len(results), actual_actions=actions, actual_episodes=episodes,
                                         parameter_updates=0, input_pins_unchanged=True, elapsed_seconds=time.monotonic()-start))
        write(output/'exit.json', dict(exit_code=0, elapsed_seconds=time.monotonic()-start))
        print(json.dumps(dict(actual_actions=actions, actual_episodes=episodes, elapsed_seconds=time.monotonic()-start)), flush=True)
    except BaseException:
        write(output/'exit.json', dict(exit_code=1, elapsed_seconds=time.monotonic()-start, traceback=traceback.format_exc()))
        raise


if __name__ == '__main__':
    main()
