"""Read stored events only; no model/environment execution or new learning."""
import bisect
import gzip
import hashlib
import json
import math
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent
RUN = HERE/'run1'


def main():
    contract = json.loads((HERE/'contract.json').read_text(encoding='utf-8'))
    reported = json.loads((RUN/'result.json').read_text(encoding='utf-8'))
    pins = json.loads((RUN/'inputs.json').read_text(encoding='utf-8'))
    assert all(hashlib.sha256((HERE/name).read_bytes()).hexdigest() == h for name, h in pins.items())
    rebuilt = {}
    total = 0
    terminal_events = 0
    unique_weights = set()
    new_condition_queries = 0
    by_task = {}
    for task in contract['tasks']:
        by_task[task] = {}
        for variant in contract['variants']:
            rows = []
            for seed in contract['seeds']:
                folder = RUN/f'{task}_{seed}'
                native = json.loads((folder/f'{variant}.json').read_text(encoding='utf-8'))
                assert native['weights_before'] == native['weights_after']
                assert native['parameter_updates'] == 0
                unique_weights.add(native['weights_after'])
                scores = []
                ids, contexts = set(), set()
                current_episode, next_step = 0, 0
                previous_next = None
                with gzip.open(folder/f'{variant}.jsonl.gz', 'rt', encoding='utf-8') as raw:
                    for line in raw:
                        r = json.loads(line)
                        event = r['event']
                        assert event['id'] not in ids
                        ids.add(event['id'])
                        assert r['parameter_updates'] == 0
                        assert r['episode'] == current_episode and r['step'] == next_step
                        assert r['memory_events_after'] == len(ids)
                        if next_step:
                            assert previous_next == event['source']
                        p = r['policy']
                        assert all(math.isfinite(v) and v >= 0 for v in p)
                        assert abs(sum(p)-1) < 1e-12
                        cdf = []
                        for value in p:
                            cdf.append(value+(cdf[-1] if cdf else 0))
                        assert bisect.bisect_right(cdf, r['draw']) == event['action']
                        assert all(event_id in ids and event_id != event['id']
                                   for references in r['references'] for event_id, weight in references if weight > 0)
                        x = tuple(event['source'])
                        new_condition_queries += int(x not in contexts)
                        contexts.add(x)
                        previous_next = event['next']
                        total += 1
                        if event['terminal']:
                            score = sum(g*y for g, y in zip(r['goal'], event['feedback']))
                            assert score == r['score']
                            assert next_step+1 == (2 if task == 'delayed' else 1)
                            scores.append(score)
                            terminal_events += 1
                            current_episode += 1
                            next_step = 0
                        else:
                            assert r['score'] == 0.
                            next_step += 1
                assert len(scores) == contract['episodes_per_run']
                assert len(ids) == native['actual_actions'] == native['memory_events']
                assert scores == [x['success'] for x in native['episodes']]
                metrics = dict(first32=statistics.mean(scores[:32]), last32=statistics.mean(scores[-32:]),
                               middle32=statistics.mean(scores[32:64]), reversal_early32=statistics.mean(scores[64:96]),
                               all_success=statistics.mean(scores))
                assert all(metrics[k] == native[k] for k in metrics)
                rows.append(metrics)
            by_task[task][variant] = rows
            rebuilt.setdefault(task, {})[variant] = {k: statistics.mean(r[k] for r in rows) for k in rows[0]}
            assert all(rebuilt[task][variant][k] == reported['summary'][task][variant][k] for k in rows[0])
    assert total == contract['actual_action_budget'] == reported['actual_actions']
    assert terminal_events == contract['actual_episode_budget'] == reported['actual_episodes']
    contrasts = {}
    for task, groups in by_task.items():
        contrasts[task] = {}
        for comparator in ('one_step', 'context_blind', 'no_history'):
            diffs = [a['last32']-b['last32'] for a, b in zip(groups['full'], groups[comparator])]
            contrasts[task][comparator] = dict(mean=statistics.mean(diffs), per_seed=diffs,
                                               positive=sum(d > 0 for d in diffs), negative=sum(d < 0 for d in diffs),
                                               zero=sum(d == 0 for d in diffs))
    out = dict(status='stored_results_match', actual_events_read=total, episodes_rebuilt=terminal_events,
               source_pins_unchanged=len(pins), weight_program_variants=len(unique_weights),
               all_run_weights_unchanged=True, new_condition_queries=new_condition_queries,
               new_environment_calls=0, parameter_updates=0, contrasts=contrasts,
               limits='Internal stored-record arithmetic and chronology check, not an independent replication or a causal proof')
    with (RUN/'stored_review.json').open('x', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps({k:v for k,v in out.items() if k != 'contrasts'}))


if __name__ == '__main__':
    main()
