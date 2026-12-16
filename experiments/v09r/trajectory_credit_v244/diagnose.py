"""Posthoc actual two-step choice chain; evaluator mechanics never enter learner."""
import gzip
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
WINDOWS={'first32':(0,32),'post_early32':(64,96),'last32':(96,128),'all':(0,128)}


def main():
    c=json.loads((HERE/'contract.json').read_text()); output=HERE/'run1'
    chains={v:{w:dict(episodes=0,first_correct=0,success=0,time_first=[],time_second=[]) for w in WINDOWS} for v in c['variants']}
    for seed in c['seeds']:
        permutation=np.random.default_rng(seed).permutation(3)
        for variant in c['variants']:
            with gzip.open(output/f'delayed_{seed}/{variant}.jsonl.gz','rt',encoding='utf-8') as f:
                rows=[json.loads(line) for line in f]
            for first,second in zip(rows[::2],rows[1::2]):
                assert first['step']==0 and second['step']==1 and first['episode']==second['episode']
                ci=int(first['event']['source'][0]>0)
                correct_first=first['event']['action']==permutation[ci]
                success=correct_first and second['event']['action']==permutation[(ci+2)%3]
                assert float(success)==second['score']
                times=[]
                for row in (first,second):
                    allocation=np.array(row['detail']['allocation'])
                    if allocation.ndim==2: allocation=allocation[row['event']['action']]
                    times.append(allocation.reshape(7,3).sum(0))
                for w,(lo,hi) in WINDOWS.items():
                    if lo<=first['episode']<hi:
                        entry=chains[variant][w]; entry['episodes']+=1
                        entry['first_correct']+=int(correct_first); entry['success']+=int(success)
                        entry['time_first'].append(times[0]); entry['time_second'].append(times[1])
    for windows in chains.values():
        for e in windows.values():
            e['first_accuracy']=e['first_correct']/e['episodes']
            e['second_accuracy_given_first_correct']=e['success']/e['first_correct']
            e['success_rate']=e['success']/e['episodes']
            e['time_first']=np.mean(e['time_first'],axis=0).tolist()
            e['time_second']=np.mean(e['time_second'],axis=0).tolist()
    result=dict(actual_delayed_chain=chains,new_environment_calls=0,parameter_updates=0,
        interpretation='Post-result reconstruction of executed choices. Correct actions use evaluator mechanics only here; different policy trajectories do not constitute common-state causal attribution.')
    with (output/'diagnostic.json').open('x',encoding='utf-8',newline='\n') as f: json.dump(result,f,indent=2); f.write('\n')
    for v,windows in chains.items(): print(v,json.dumps(windows['first32']))


if __name__=='__main__': main()
