"""Stored-event arithmetic only: actual outcomes, prequential errors and allocations."""
import bisect
import gzip
import hashlib
import json
import math
from pathlib import Path
import statistics
import struct

HERE = Path(__file__).resolve().parent
RUN = HERE/'run1'


def f32(x):
    return struct.unpack('f', struct.pack('f', x))[0]


def mean(xs):
    return statistics.mean(xs)


def main():
    c = json.loads((HERE/'contract.json').read_text())
    summary = json.loads((RUN/'result.json').read_text())
    model = json.loads((RUN/'model.json').read_text())
    pins = json.loads((RUN/'inputs.json').read_text())
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == h for p,h in pins.items())
    k = model['experts']
    rho = f32(math.exp(-1/c['adaptation']['error_time_constant']))
    one_minus_rho = f32(1-math.exp(-1/c['adaptation']['error_time_constant']))
    eta = c['adaptation']['eta']
    # Double precision recomputation of recorded float32 operators, not a fitted tolerance.
    state_tolerance, allocation_tolerance = 2e-6, 2e-5
    windows = {'first32':(0,32),'middle32':(32,64),'post_early32':(64,96),'last32':(96,128),'all':(0,128)}
    total, terminal_total = 0, 0
    max_state_error, max_allocation_error, max_mixture_error = 0., 0., 0.
    runs = {}
    for task in c['tasks']:
        runs[task] = {}
        for variant in c['variants']:
            variants = []
            for seed in c['seeds']:
                folder = RUN/f'{task}_{seed}'
                native = json.loads((folder/f'{variant}.json').read_text())
                assert native['weights_before'] == native['weights_after'] and native['parameter_updates'] == 0
                state = [0.]*k
                scores, mse, ids = [], [], set()
                episode, step = 0, 0
                previous_next = None
                with gzip.open(folder/f'{variant}.jsonl.gz', 'rt', encoding='utf-8') as raw:
                    for line in raw:
                        r = json.loads(line)
                        e = r['event']
                        assert e['id'] not in ids
                        assert r['episode'] == episode and r['step'] == step
                        assert r['parameter_updates'] == 0
                        assert all(i in ids for refs in r['references'] for i,w in refs if w > 0)
                        if step:
                            assert previous_next == e['source']
                        previous_next = e['next']
                        p = r['policy']
                        assert all(math.isfinite(x) and x >= 0 for x in p)
                        assert abs(sum(p)-1) < 1e-12
                        cdf = []
                        for value in p:
                            cdf.append(value+(cdf[-1] if cdf else 0))
                        assert bisect.bisect_right(cdf, r['draw']) == e['action']
                        expected_logits = [q/c['model']['temperature'] for q in r['q']]
                        highest = max(expected_logits)
                        ee = [math.exp(q-highest) for q in expected_logits]
                        expected_p = [(1-c['model']['exploration'])*x/sum(ee)+c['model']['exploration']/len(ee) for x in ee]
                        assert max(abs(x-y) for x,y in zip(expected_p,p)) < 2e-6
                        actual = e['feedback']
                        mse.append((episode, mean((x-y)**2 for x,y in zip(r['outcome_mean'],actual))))
                        if variant != 'v234':
                            err = max(abs(a-b) for a,b in zip(state,r['loss_state_before']))
                            max_state_error = max(max_state_error,err)
                            assert err < state_tolerance
                            active = list(range(k))
                            if variant == 'scope_only':
                                active = [i for i in active if model['time_constants'][model['expert_age'][i]] == 32.]
                            if variant == 'age_only':
                                active = [i for i in active if model['expert_scope'][i] == 0]
                            logits = {i:0. if variant == 'uniform_bank' else -eta*state[i] for i in active}
                            high = max(logits.values())
                            masses = {i:math.exp(v-high) for i,v in logits.items()}
                            denom = sum(masses.values())
                            weights = [masses.get(i,0.)/denom for i in range(k)]
                            err = max(abs(a-b) for a,b in zip(weights,r['allocation']))
                            max_allocation_error = max(max_allocation_error,err)
                            assert err < allocation_tolerance
                            predictions = r['expert_selected_mean']
                            mixed = [sum(w*mu[f] for w,mu in zip(r['allocation'],predictions)) for f in range(len(actual))]
                            err = max(abs(a-b) for a,b in zip(mixed,r['outcome_mean']))
                            max_mixture_error = max(max_mixture_error,err)
                            assert err < 2e-6
                            losses = [mean((a-b)**2 for a,b in zip(mu,actual)) for mu in predictions]
                            state = [rho*l+one_minus_rho*e for l,e in zip(state,losses)]
                        ids.add(e['id'])
                        assert r['memory_events_after'] == len(ids)
                        total += 1
                        if e['terminal']:
                            value = sum(g*y for g,y in zip(r['goal'],actual))
                            assert value == r['score']
                            assert step+1 == (2 if task == 'delayed' else 1)
                            scores.append(value)
                            terminal_total += 1
                            episode += 1
                            step = 0
                        else:
                            assert r['score'] == 0.
                            step += 1
                assert len(scores) == c['episodes_per_run']
                assert len(ids) == native['actual_actions'] == native['memory_events']
                assert scores == [e['success'] for e in native['episodes']]
                metrics = {name:mean(scores[lo:hi]) for name,(lo,hi) in windows.items()}
                assert all(metrics[name] == native[name] for name in windows)
                for name,(lo,hi) in windows.items():
                    assert abs(mean(v for ep,v in mse if lo <= ep < hi)-native['prediction_mse'][name]) < 2e-6
                if variant != 'v234':
                    err = max(abs(a-b) for a,b in zip(state,native['final_error_state']))
                    max_state_error = max(max_state_error,err)
                    assert err < state_tolerance
                variants.append(metrics)
            runs[task][variant] = variants
            assert all(mean(v[name] for v in variants) == summary['summary'][task][variant][name] for name in windows)
    assert total == c['actual_action_budget'] and terminal_total == c['actual_episode_budget']
    contrasts = {}
    for task, variants in runs.items():
        contrasts[task] = {}
        for control in ('v234','uniform_bank','scope_only','age_only'):
            comparisons = {}
            for window in windows:
                differences = [a[window]-b[window] for a,b in zip(variants['adaptive'],variants[control])]
                comparisons[window] = dict(mean=mean(differences), per_seed=differences,
                                           positive=sum(d>0 for d in differences), negative=sum(d<0 for d in differences),
                                           zero=sum(d==0 for d in differences))
            contrasts[task][control] = comparisons
    result = dict(status='stored_results_match', events_read=total, episodes_rebuilt=terminal_total,
                  source_pins_unchanged=len(pins), all_run_parameters_unchanged=True, parameter_updates=0,
                  max_error_state_difference=max_state_error, max_allocation_difference=max_allocation_error,
                  max_mixture_mean_difference=max_mixture_error, state_tolerance=state_tolerance,
                  allocation_tolerance=allocation_tolerance, contrasts=contrasts,
                  new_environment_calls=0, limits='Internal arithmetic and causal-order check of stored records; not an independent replication')
    with (RUN/'stored_review.json').open('x',encoding='utf-8') as f:
        json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write('\n')
    print(json.dumps({k:v for k,v in result.items() if k!='contrasts'}))


if __name__ == '__main__':
    main()
