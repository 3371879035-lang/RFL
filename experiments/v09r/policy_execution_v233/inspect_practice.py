"""Reproduce the posthoc local-pair/global-task summaries from stored files only."""
from pathlib import Path
import json,gzip,statistics

P=Path(__file__).resolve().parent
GROUPS=('Q-reference','temporal-AWR','temporal-AWR-sampled','temporal-Qpolicy-sampled','temporal-Qpolicy-open')

def main():
    out={}
    for domain in ('pursuit','generic'):
        out[domain]={}
        for group in GROUPS:
            pairs=[];gates=[];value=[];distances=[]
            for seed in (317,331,337):
                d=P/f'pilot_run1/{domain}_{seed}';r=json.loads((d/'result.json').read_text())
                for row in r['evaluations']['6'][group]['deploy']['rows']:
                    value.append(row['score']/100 if domain=='pursuit' else float(row['success'])+1/(1+row['distance']))
                    if domain=='generic':distances.append(row['distance'])
                for round in range(1,7):
                    with gzip.open(d/f'round{round:04d}_{group}.jsonl.gz','rt',encoding='utf-8') as f:
                        for line in f:
                            v=json.loads(line)
                            if v.get('kind')=='round_log':events=v['events']
                    pair=next((x for x in events if x['kind']=='actual_pair'),None)
                    gate=next((x for x in events if x['kind']=='full_task_gate'),None)
                    if pair:pairs.append(pair['delta'])
                    if gate:gates.append(dict(seed=seed,round=round,local_delta=pair['delta'],global_differences=gate['differences'],global_mean=statistics.mean(gate['differences']),passed=gate['passed']))
            out[domain][group]=dict(mean_actual_deploy_undiscounted_utility=statistics.mean(value),mean_distance=statistics.mean(distances) if distances else None,
                pair_positive_negative_zero=[sum(v>0 for v in pairs),sum(v<0 for v in pairs),sum(v==0 for v in pairs)],
                gate_positive_negative_zero=[sum(g['global_mean']>0 for g in gates),sum(g['global_mean']<0 for g in gates),sum(g['global_mean']==0 for g in gates)],gates=gates)
    return dict(environment_steps=0,optimizer_calls=0,source='Stored round logs and already reported evaluation rows; no new training or environment evaluation',results=out)

if __name__=='__main__':
    # Do not overwrite the original analysis artifact.
    value=main();existing=json.loads((P/'practice_diagnostics.json').read_text())
    assert value==existing
    print('Stored practice diagnostics match; environment steps 0.')
