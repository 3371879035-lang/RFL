"""New bounded task matrix; outcomes come only from actual selected actions."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
import gzip
import hashlib
import json
from pathlib import Path
import time
import traceback

import numpy as np
import torch

from network import Config, EventMemory, WrittenFeedbackNet, load_model, save_model, weight_hash

HERE = Path(__file__).resolve().parent


def write(path, value):
    with Path(path).open('x', encoding='utf-8', newline='\n') as output:
        json.dump(value, output, ensure_ascii=False, indent=2, allow_nan=False)
        output.write('\n')


class World:
    """Evaluator-side mechanics; nothing here is imported by the neural program."""
    def __init__(self, task, seed, episodes):
        self.task = task
        rng = np.random.default_rng(seed)
        self.permutation = rng.permutation(3)
        self.contexts = rng.choice([-1., 1.], episodes)
        self.continuous = rng.uniform(-1., 1., episodes)
        self.nuisance = rng.uniform(-.15, .15, (episodes, 2))
        self.noise = rng.random(episodes)

    def reset(self, episode):
        self.episode = episode
        self.stage = 0
        self.first_action = None
        self.context = float(self.contexts[episode])
        if self.task == 'continuous':
            self.context = float(self.continuous[episode])
        visible = 0. if self.task == 'hidden_context' else self.context
        self.x = np.array([visible, 0., 0., *self.nuisance[episode]], np.float32)
        self.goal = np.array([0., 1.] if self.task == 'goal_reversal' and episode >= 64 else [1., 0.], np.float32)
        return self.x.copy(), self.goal.copy()

    def step(self, action):
        ci = int(self.context > 0)
        if self.task == 'delayed' and self.stage == 0:
            self.first_action = action
            self.stage = 1
            self.x[1] = 1.
            self.x[2] = action-1.
            return self.x.copy(), np.zeros(2, np.float32), False, 0.
        if self.task == 'goal_reversal':
            feedback = np.array([float(action == self.permutation[0]), float(action == self.permutation[1])], np.float32)
        else:
            if self.task == 'continuous':
                ci = min(2, int((self.context+1)*1.5))
            if self.task == 'rule_reversal' and self.episode >= 64:
                ci = (ci+1) % 3
            correct = action == self.permutation[ci]
            if self.task == 'delayed':
                correct = self.first_action == self.permutation[ci] and action == self.permutation[(ci+2) % 3]
            if self.task == 'stochastic':
                correct = self.noise[self.episode] < (.8 if correct else .2)
            feedback = np.array([float(correct), float(not correct)], np.float32)
        self.stage += 1
        self.x[1] = float(self.stage)
        return self.x.copy(), feedback, True, float(feedback @ self.goal)


def worker(task_index, task, seed, contract, output):
    torch.set_num_threads(1)
    folder = Path(output)/f'{task}_{seed}'
    folder.mkdir()
    results = []
    for variant in contract['variants']:
        config = Config(**contract['model'])
        if variant == 'context_blind':
            config = replace(config, distance_scale=0.)
        net = WrittenFeedbackNet(config)
        memory = EventMemory(net)
        before = weight_hash(net)
        world = World(task, seed, contract['episodes_per_run'])
        rng = np.random.default_rng(900000+seed+1000*task_index)
        episodes = []
        events = 0
        squared_prediction_error = []
        started = time.monotonic()
        with gzip.open(folder/f'{variant}.jsonl.gz', 'xt', encoding='utf-8', compresslevel=2) as raw:
            for ep in range(contract['episodes_per_run']):
                x, goal = world.reset(ep)
                done = False
                step = 0
                score = 0.
                while not done:
                    prediction = net(x, goal, memory, depth=1 if variant == 'one_step' else config.depth,
                                     read_history=variant != 'no_history')
                    probabilities = prediction['probabilities'].numpy().astype(np.float64)
                    probabilities /= probabilities.sum()
                    draw = float(rng.random())
                    action = int(np.searchsorted(np.cumsum(probabilities), draw, side='right'))
                    nxt, feedback, done, score = world.step(action)
                    event_id = f'{task}/{seed}/{variant}/{ep}/{step}'
                    memory.observe(event_id, x, action, feedback, nxt, done)
                    err = float(np.mean((prediction['outcome_mean'][action].numpy()-feedback)**2))
                    squared_prediction_error.append(err)
                    record = dict(kind='actual_event', episode=ep, step=step, goal=goal.tolist(),
                                  event=memory.rows[-1], policy=probabilities.tolist(), draw=draw,
                                  q=prediction['q'].tolist(), support=prediction['support'].tolist(),
                                  unknown_mass=prediction['unknown_mass'].tolist(),
                                  outcome_mean=prediction['outcome_mean'].tolist(),
                                  outcome_disagreement=prediction['outcome_disagreement'].tolist(),
                                  references=prediction['references'], score=score,
                                  memory_events_after=len(memory), parameter_updates=0)
                    raw.write(json.dumps(record, separators=(',', ':'), allow_nan=False)+'\n')
                    events += 1
                    step += 1
                    x = nxt
                episodes.append(dict(episode=ep, success=score, steps=step))
        scores = [x['success'] for x in episodes]
        after = weight_hash(net)
        if before != after:
            raise AssertionError('Written parameters changed during actual interaction')
        result = dict(task=task, seed=seed, variant=variant, episodes=episodes,
                      first32=float(np.mean(scores[:32])), last32=float(np.mean(scores[-32:])),
                      middle32=float(np.mean(scores[32:64])), reversal_early32=float(np.mean(scores[64:96])),
                      all_success=float(np.mean(scores)), actual_actions=events, memory_events=len(memory),
                      first32_prediction_mse=float(np.mean(squared_prediction_error[:32])),
                      last32_prediction_mse=float(np.mean(squared_prediction_error[-32:])),
                      weights_before=before, weights_after=after, parameter_updates=0,
                      wall_seconds=time.monotonic()-started)
        write(folder/f'{variant}.json', result)
        if task == 'delayed' and seed == contract['seeds'][0] and variant == 'full':
            write(folder/'example_memory.json', memory.rows)
        results.append(result)
    return results


def main():
    contract = json.loads((HERE/'contract.json').read_text(encoding='utf-8'))
    output = HERE/contract['run_directory']
    output.mkdir()
    start = time.monotonic()
    sources = ['network.py', 'run.py', 'test_program.py', 'MATH.md', 'contract.json']
    pins = {name: hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in sources}
    write(output/'inputs.json', pins)
    net = WrittenFeedbackNet(Config(**contract['model']))
    save_model(net, output/'initial_program.pt')
    loaded = load_model(output/'initial_program.pt')
    assert weight_hash(net) == weight_hash(loaded)
    write(output/'model.json', dict(config=asdict(net.config), weights_sha256=weight_hash(net),
                                  parameters=sum(p.numel() for p in net.parameters()),
                                  nonzero_parameters=sum(int(torch.count_nonzero(p)) for p in net.parameters()),
                                  parameter_updates=0, reload_identical=True))
    results = []
    try:
        with ProcessPoolExecutor(max_workers=contract['workers']) as pool:
            futures = [pool.submit(worker, ti, task, seed, contract, str(output))
                       for ti, task in enumerate(contract['tasks']) for seed in contract['seeds']]
            for index, future in enumerate(as_completed(futures), 1):
                results.extend(future.result())
                if index % 8 == 0:
                    print(f'Completed {index}/{len(futures)} task/seed jobs', flush=True)
        results.sort(key=lambda r: (r['task'], r['seed'], r['variant']))
        actions = sum(r['actual_actions'] for r in results)
        episodes = sum(len(r['episodes']) for r in results)
        assert actions == contract['actual_action_budget']
        assert episodes == contract['actual_episode_budget']
        assert pins == {name: hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in sources}
        summary = {}
        for task in contract['tasks']:
            summary[task] = {}
            for variant in contract['variants']:
                rows = [r for r in results if r['task'] == task and r['variant'] == variant]
                summary[task][variant] = {metric: float(np.mean([r[metric] for r in rows]))
                                         for metric in ('first32', 'last32', 'middle32', 'reversal_early32', 'all_success')}
                summary[task][variant]['last32_per_seed'] = [r['last32'] for r in rows]
        write(output/'result.json', dict(summary=summary, runs=len(results), actual_actions=actions,
                                         actual_episodes=episodes, parameter_updates=0,
                                         input_pins_unchanged=True, elapsed_seconds=time.monotonic()-start))
        write(output/'exit.json', dict(exit_code=0, elapsed_seconds=time.monotonic()-start))
        print(json.dumps(dict(actual_actions=actions, actual_episodes=episodes, elapsed_seconds=time.monotonic()-start)), flush=True)
    except BaseException:
        write(output/'exit.json', dict(exit_code=1, elapsed_seconds=time.monotonic()-start, traceback=traceback.format_exc()))
        raise


if __name__ == '__main__':
    main()
