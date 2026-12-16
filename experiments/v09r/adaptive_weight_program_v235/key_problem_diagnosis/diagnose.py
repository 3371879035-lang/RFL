"""Read-only mechanism diagnosis, not another environment experiment.

Fixed scope: all eight V235 adaptive histories for stochastic and delayed tasks,
last 32 episodes. Reconstruct the recorded computation, then change allocation
only on exactly the same history/query. No environment calls, parameter fitting,
alternative action execution, or feedback insertion. Report policy changes, NOT
counterfactual success rates. Task answers are used only for external scoring.
"""
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(1)
HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
CONTRACT = json.loads((PARENT / 'contract.json').read_text(encoding='utf-8'))
C = CONTRACT['model']
MASKS = torch.cat((torch.ones(1, 5), torch.zeros(1, 5), torch.eye(5))).double()
TAUS = torch.tensor(CONTRACT['adaptation']['time_constants']).repeat(7).double()
SCOPES = ['all', 'none'] + [f'coordinate_{i}' for i in range(5)]


def tensor(value):
    return torch.tensor(value, dtype=torch.float64)


def softmax(q):
    return (1-C['exploration'])*(q/C['temperature']).softmax(-1)+C['exploration']/3


def kernels(queries, sources, count):
    distance = torch.einsum('qnd,sd->sqn', (queries[:, None]-sources[None]).abs(), MASKS)
    spatial = torch.exp(-C['distance_scale']*distance).repeat_interleave(3, 0)
    age = torch.arange(count-1, -1, -1, dtype=torch.float64)
    return spatial*torch.exp(-age[None, :]/TAUS[:, None])[:, None, :]


def pool(k, identity, allocation):
    denom = k @ identity + C['prior_mass']
    return torch.einsum('kqn,kqa->qan', k, allocation[:, None, None]/denom)*identity.T[None]


def evaluate(query_pool, next_pool, feedback, goal, live):
    reward = feedback @ goal
    values = reward
    for _ in range(C['depth']-1):
        if len(live):
            continuation = (next_pool @ values).max(-1).values
            values = reward.clone()
            values[live] += C['discount']*continuation
    q = query_pool[0] @ values
    return q, softmax(q)


def mean_rows(rows):
    keys = rows[0].keys()
    return {key: float(np.mean([r[key] for r in rows])) for key in keys}


def main():
    files = [PARENT/'run1'/f'{task}_{seed}'/'adaptive.jsonl.gz'
             for task in ('stochastic', 'delayed') for seed in CONTRACT['seeds']]
    source_paths = files + [PARENT/'adaptive.py', PARENT/'contract.json',
                           PARENT.parent/'weight_program_core_v234'/'run.py']
    pins = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}
    records = []
    max_q_error = max_policy_error = max_mean_error = 0.
    duplicate_kernel_error = 0.
    loss_sums = {stage: np.zeros(21) for stage in (0, 1)}
    scope_sums = {stage: np.zeros(7) for stage in (0, 1)}
    stage_counts = {0: 0, 1: 0}
    first_step_nonzero_feedback = 0
    all_delayed_first_steps = 0
    input_records = 0

    for task in ('stochastic', 'delayed'):
        for seed in CONTRACT['seeds']:
            # Reconstruct evaluator mapping only; never enters any predictor.
            permutation = np.random.default_rng(seed).permutation(3)
            path = PARENT/'run1'/f'{task}_{seed}'/'adaptive.jsonl.gz'
            with gzip.open(path, 'rt', encoding='utf-8') as handle:
                history = [json.loads(line) for line in handle]
            input_records += len(history)
            sources = tensor([r['event']['source'] for r in history])
            successors = tensor([r['event']['next'] for r in history])
            feedback = tensor([r['event']['feedback'] for r in history])
            actions = torch.tensor([r['event']['action'] for r in history])
            terminal = torch.tensor([r['event']['terminal'] for r in history])
            identities = torch.eye(3, dtype=torch.float64)[actions]

            for n, r in enumerate(history):
                if task == 'delayed' and r['step'] == 0:
                    all_delayed_first_steps += 1
                    first_step_nonzero_feedback += int(bool(feedback[n].abs().sum()))
                if r['episode'] < 96:
                    continue
                x = sources[n:n+1]
                k = kernels(x, sources[:n], n)
                live = torch.where(~terminal[:n])[0]
                nk = kernels(successors[live], sources[:n], n) if len(live) else None
                identity = identities[:n]
                goal = tensor(r['goal'])
                original = tensor(r['allocation'])
                allocations = {'recorded_mix': original}
                full = original.clone()
                full[3:] = 0
                full /= full.sum()
                allocations['full_scope_same_age_ratio'] = full
                if task == 'stochastic':
                    # none, stage-only and branch-only are exactly equivalent on
                    # these observed one-step inputs. Correct their multiplicity
                    # at the current query, without rewriting past updates.
                    duplicate_kernel_error = max(duplicate_kernel_error,
                        float((k[3:6]-k[9:12]).abs().max()),
                        float((k[3:6]-k[12:15]).abs().max()))
                    adjusted = original.clone()
                    for start in (3, 9, 12):
                        adjusted[start:start+3] /= 3
                    adjusted /= adjusted.sum()
                    allocations['equivalent_scope_prior_adjusted_now'] = adjusted

                if task == 'delayed':
                    stage = r['step']
                    errors = ((np.array(r['expert_selected_mean'])-feedback[n].numpy())**2).mean(1)
                    loss_sums[stage] += errors
                    scope_sums[stage] += original.numpy().reshape(7, 3).sum(1)
                    stage_counts[stage] += 1

                for label, allocation in allocations.items():
                    qp = pool(k, identity, allocation)
                    npool = pool(nk, identity, allocation) if len(live) else None
                    q, policy = evaluate(qp, npool, feedback[:n], goal, live)
                    if label == 'recorded_mix':
                        max_q_error = max(max_q_error, float((q-tensor(r['q'])).abs().max()))
                        max_policy_error = max(max_policy_error, float((policy-tensor(r['policy'])).abs().max()))
                        predicted = qp[0, int(actions[n])] @ feedback[:n]
                        max_mean_error = max(max_mean_error, float((predicted-tensor(r['outcome_mean'])).abs().max()))
                    wrong_stage = sources[:n, 1] != sources[n, 1]
                    wrong_context = sources[:n, 0] != sources[n, 0]
                    row = dict(task=task, seed=seed, episode=r['episode'], step=r['step'],
                               configuration=label, q=q.tolist(), policy=policy.tolist(),
                               transfer_from_other_stage=float(qp[0, :, wrong_stage].sum(-1).mean()),
                               transfer_from_other_context=float(qp[0, :, wrong_context].sum(-1).mean()))
                    ci = int(sources[n, 0] > 0)
                    if task == 'stochastic' or r['step'] == 0:
                        best = int(permutation[ci])
                        row['best_action_probability'] = float(policy[best])
                        row['best_action_margin'] = float(q[best]-q[torch.arange(3) != best].max())
                    if task == 'delayed' and r['step'] == 1:
                        first_action = int(round(float(sources[n, 2])+1))
                        row['dead_branch_by_task_definition'] = first_action != int(permutation[ci])
                        row['maximum_predicted_value'] = float(q.max())
                        # Actual evaluator is two-step terminal here; all actions
                        # have zero true success value after a wrong first action.
                    records.append(row)

    assert max_q_error < 1e-5, max_q_error
    assert max_policy_error < 1e-5, max_policy_error
    assert max_mean_error < 1e-5, max_mean_error
    assert pins == {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}
    summary = {}
    for task in ('stochastic', 'delayed'):
        summary[task] = {}
        labels = sorted({r['configuration'] for r in records if r['task'] == task})
        for label in labels:
            rows = [r for r in records if r['task'] == task and r['configuration'] == label]
            decisions = [r for r in rows if 'best_action_probability' in r]
            entry = dict(scored_decisions=len(decisions),
                mean_best_action_probability=float(np.mean([r['best_action_probability'] for r in decisions])),
                mean_best_action_margin=float(np.mean([r['best_action_margin'] for r in decisions])),
                per_seed_mean_best_action_probability={str(seed): float(np.mean([r['best_action_probability'] for r in decisions if r['seed'] == seed])) for seed in CONTRACT['seeds']})
            entry['transfer_by_step'] = {str(step): mean_rows([
                {field:r[field] for field in ('transfer_from_other_stage','transfer_from_other_context')}
                for r in rows if r['step'] == step]) for step in sorted({r['step'] for r in rows})}
            dead = [r for r in rows if r.get('dead_branch_by_task_definition')]
            if dead:
                entry['already_unsuccessful_branch'] = dict(queries=len(dead),
                    true_best_success_value=0., mean_maximum_predicted_value=float(np.mean([r['maximum_predicted_value'] for r in dead])))
            summary[task][label] = entry
    loss_table = {str(stage): {
        name: dict(mean_squared_error_by_age=(loss_sums[stage]/stage_counts[stage]).reshape(7,3)[s].tolist(),
                   mean_allocation=float(scope_sums[stage][s]/stage_counts[stage]))
        for s,name in enumerate(SCOPES)} for stage in (0,1)}
    output = dict(kind='post_result_same_history_computational_intervention',
        new_environment_calls=0, parameter_updates=0, actual_counterfactual_success_measured=False,
        original_records_read=input_records, replayed_queries=sum(1 for r in records if r['configuration']=='recorded_mix'),
        reconstruction_max_errors=dict(q=max_q_error, policy=max_policy_error, outcome_mean=max_mean_error),
        equivalent_scope_kernel_max_difference=duplicate_kernel_error,
        delayed_first_steps=dict(records=all_delayed_first_steps, nonzero_immediate_feedback=first_step_nonzero_feedback),
        delayed_error_and_allocation_by_stage=loss_table, summary=summary,
        inputs_sha256=pins, inputs_unchanged=True,
        limitations=['Alternatives reuse the recorded adaptive history and error state; they are not new rollouts.',
                    'Changing allocation also changes prior mass and support mixing; this is not an isolated estimate of each source of performance loss.',
                    'External optimal-action labels and terminal semantics are evaluation only, never predictor inputs.',
                    'No new scientific success-rate estimate or model adoption is claimed.'])
    with (HERE/'results.json').open('x', encoding='utf-8', newline='\n') as f:
        json.dump(output, f, ensure_ascii=False, indent=2); f.write('\n')
    with gzip.open(HERE/'query_interventions.jsonl.gz', 'xt', encoding='utf-8') as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False, separators=(',',':'))+'\n')
    print(json.dumps({k:output[k] for k in ('new_environment_calls','parameter_updates','replayed_queries',
        'reconstruction_max_errors','equivalent_scope_kernel_max_difference','summary')}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
