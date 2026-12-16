"""Same-history algebraic diagnosis, no learner or environment execution."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'trajectory_credit_v244'
spec=importlib.util.spec_from_file_location('v244_numpy',OLD/'arithmetic.py')
arithmetic=importlib.util.module_from_spec(spec);spec.loader.exec_module(arithmetic)


def main():
    contract=json.loads((HERE/'diagnosis_contract.json').read_text(encoding='utf-8'))
    prior=json.loads((OLD/'contract.json').read_text(encoding='utf-8'))
    c,ad=prior['model'],prior['adaptation']
    rows=[]; pins={}; max_q_error=0.
    for seed in contract['seeds']:
        src=OLD/'run1'/f'delayed_{seed}'/'episode_path.jsonl.gz'
        pins[str(src)]=hashlib.sha256(src.read_bytes()).hexdigest()
        perm=np.random.default_rng(seed).permutation(3)  # evaluator only
        hist=[]; errors={k:[] for k in ('joint','outcome','mean')}; keys=[]
        with gzip.open(src,'rt',encoding='utf-8') as stream:
            for line in stream:
                row=json.loads(line)
                if row['episode']>=32: break
                e=row['event']; x=np.array(e['source']); n=len(hist)
                # At the last step, no successful alternative exists if the earlier action was wrong.
                correct=int(perm[int(x[0]>0)]) if row['step']==0 else int(perm[(int(x[0]>0)+2)%3])
                reachable=(row['step']==0 or int(x[2]+1)==perm[int(x[0]>0)])
                item=dict(seed=seed,episode=row['episode'],step=row['step'],correct=correct,reachable=bool(reachable),action=e['action'],methods={})
                if n:
                    live=np.array([i for i,z in enumerate(hist) if not z['terminal']],int)
                    queries=[e['source']]+[hist[i]['next'] for i in live]
                    r=arithmetic.read(queries,hist,errors,keys,'episode_path',c,ad)
                    pools={'original_mixture':r['pooled'],
                           'full_scope_same_time_credit':np.einsum('qat,tqan->qan',r['temporal_allocation'],r['distribution'][:3,...,1:])}
                    rewards=np.array([z['feedback'] for z in hist])@np.array(row['goal'])
                    sources=np.array([z['source'] for z in hist])
                    for name,pool in pools.items():
                        value=rewards.copy()
                        for _ in range(c['depth']-1):
                            updated=rewards.copy();updated[live]+=c['discount']*(pool[1:]@value).max(-1);value=updated
                        q=pool[0]@value
                        if name=='original_mixture': max_q_error=max(max_q_error,float(np.max(np.abs(q-row['q']))))
                        direct=pool[0]@rewards
                        policy=(1-c['exploration'])*arithmetic.softmax(q/c['temperature'])+c['exploration']/c['actions']
                        wrong=[a for a in range(c['actions']) if a!=correct]
                        item['methods'][name]=dict(q=q.tolist(),direct=direct.tolist(),future=(q-direct).tolist(),
                            correct_probability=float(policy[correct]),correct_margin=float(q[correct]-q[wrong].max()),
                            different_stage_mass=(pool[0]@(sources[:,1]!=x[1])).tolist(),
                            different_context_mass=(pool[0]@(sources[:,0]!=x[0])).tolist(),
                            unknown=(1-pool[0].sum(-1)).tolist())
                else:
                    for name in contract['methods']:
                        item['methods'][name]=dict(q=[0.]*3,direct=[0.]*3,future=[0.]*3,correct_probability=1/3,correct_margin=0.,different_stage_mass=[0.]*3,different_context_mass=[0.]*3,unknown=[1.]*3)
                rows.append(item)
                hist.append(e)
                errors['joint'].append(row['detail']['score']['error'])
                errors['outcome'].append(row['detail']['outcome_score']['error'])
                errors['mean'].append(row['detail']['mean_score']['error'])
                keys.append(row['detail']['profile_before'])
    assert len(rows)==contract['planned_records']
    assert max_q_error<4e-5,max_q_error
    summary={}
    for step in (0,1):
        subset=[r for r in rows if r['step']==step and r['reachable']]
        summary[str(step)]={'records':len(subset),'methods':{}}
        for name in contract['methods']:
            ds=[r['methods'][name] for r in subset]
            summary[str(step)]['methods'][name]={k:float(np.mean([d[k] for d in ds])) for k in ('correct_probability','correct_margin')}
            summary[str(step)]['methods'][name]['positive_correct_margin']=sum(d['correct_margin']>1e-7 for d in ds)
        diffs=[r['methods']['full_scope_same_time_credit']['correct_probability']-r['methods']['original_mixture']['correct_probability'] for r in subset]
        summary[str(step)]['full_probability_better_equal_worse']=[sum(x>1e-6 for x in diffs),sum(abs(x)<=1e-6 for x in diffs),sum(x< -1e-6 for x in diffs)]
        for kind in ('direct','future','different_stage_mass','different_context_mass'):
            ds=[]
            for r in subset:
                m=r['methods']['original_mixture'];a=r['correct'];b=max([b for b in range(3) if b!=a],key=lambda b:m['q'][b])
                ds.append(m[kind][a]-m[kind][b])
            summary[str(step)][kind+'_correct_minus_best_wrong']=float(np.mean(ds))
    result=dict(summary=summary,rows=rows,max_original_q_difference=max_q_error,input_pins=pins,new_environment_calls=0,parameter_updates=0,
        limit='Only alternate values on the same recorded history. No counterfactual episodes, no returns from unexecuted actions. Evaluator correctness not used by a learner.')
    with (HERE/'diagnosis.json').open('x',encoding='utf-8') as f: json.dump(result,f,ensure_ascii=False,indent=2)
    print(json.dumps({k:v for k,v in result.items() if k not in ('rows','input_pins')},ensure_ascii=False,indent=2))


if __name__=='__main__': main()
