"""Post-result evaluator-only decomposition of captured two-step choices."""
import gzip
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
WINDOWS={'first32':(0,32),'last32':(96,128),'all':(0,128)}


def main():
    c=json.loads((HERE/'contract.json').read_text(encoding='utf-8'))
    result={}; records=0
    for variant in c['variants']:
        episode_rows=[]; steps=[]
        for seed in c['seeds']:
            # Reconstruct the already-fixed evaluator permutation, not a new task.
            permutation=np.random.default_rng(seed).permutation(3)
            with gzip.open(HERE/'run1'/f'delayed_{seed}'/f'{variant}.jsonl.gz','rt',encoding='utf-8') as f:
                rows=[json.loads(line) for line in f]
            records+=len(rows); steps.extend(rows)
            for r0,r1 in zip(rows[::2],rows[1::2]):
                assert r0['step']==0 and r1['step']==1 and r0['episode']==r1['episode']
                assert r0['event']['feedback']==[0.,0.]
                context=int(r0['event']['source'][0]>0)
                first_correct=int(r0['event']['action']==permutation[context])
                second_correct=int(r1['event']['action']==permutation[(context+2)%3])
                assert first_correct*second_correct==r1['score']
                episode_rows.append(dict(seed=seed,episode=r0['episode'],first_correct=first_correct,
                                         second_correct=second_correct,success=r1['score']))
        result[variant]={}
        for window,(lo,hi) in WINDOWS.items():
            rows=[r for r in episode_rows if lo<=r['episode']<hi]
            first=sum(r['first_correct'] for r in rows); both=sum(r['success'] for r in rows)
            entry=dict(episodes=len(rows),first_correct=first,successful=both,
                       first_correct_rate=first/len(rows),second_correct_given_first_correct=both/first,
                       success_rate=both/len(rows),stages={})
            for stage in (0,1):
                rs=[r for r in steps if lo<=r['episode']<hi and r['step']==stage]
                bound=c['model']['discount'] if stage==0 else 1.
                entry['stages'][str(stage)]=dict(count=len(rs),
                    chosen_predicted_immediate=float(np.mean([r['outcome_mean'][0] for r in rs])),
                    qmax_mean=float(np.mean([max(r['q']) for r in rs])),
                    qmax_exceeds_true_task_bound=sum(max(r['q'])>bound+1e-6 for r in rs))
            result[variant][window]=entry
    document=dict(post_result_diagnostic=True,records_read=records,new_environment_calls=0,parameter_updates=0,
                  scope='Evaluator-only known delayed-task mechanics; no truth or correct-action labels are provided to any model.',
                  limit='The chain decomposition identifies where choices fail; it is not a unique causal explanation for learned policy differences.',
                  result=result)
    with (HERE/'run1/delay_diagnostic.json').open('x',encoding='utf-8',newline='\n') as f:
        json.dump(document,f,ensure_ascii=False,indent=2); f.write('\n')
    for variant in c['variants']:
        r=result[variant]['first32']
        print(variant,json.dumps({k:v for k,v in r.items() if k!='stages'}))
    print(json.dumps(dict(records_read=records,new_environment_calls=0)))


if __name__=='__main__': main()
