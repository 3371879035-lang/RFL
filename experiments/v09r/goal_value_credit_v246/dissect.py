"""Same-history pre-action value projection; no learner or environment execution."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import gzip,hashlib,importlib.util,json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('old_arithmetic',HERE.parent/'trajectory_credit_v244/arithmetic.py')
ar=importlib.util.module_from_spec(spec);spec.loader.exec_module(ar)


def main():
    dc=json.loads((HERE/'diagnosis_contract.json').read_text(encoding='utf-8'))
    c=json.loads((HERE.parent/'decision_support_v245/contract.json').read_text(encoding='utf-8'))
    cfg,ad=c['model'],c['adaptation'];output=[];pins={};qerr=0.
    for seed in dc['seeds']:
        src=HERE.parent/dc['source']/f'delayed_{seed}'/'v244_path.jsonl.gz'
        pins[str(src)]=hashlib.sha256(src.read_bytes()).hexdigest()
        hist=[];errors={k:[] for k in ('joint','outcome','mean')};keys=[]
        with gzip.open(src,'rt',encoding='utf-8') as f:
            for line in f:
                row=json.loads(line)
                if row['episode']>=32:break
                e=row['event'];a=e['action'];g=np.array(row['goal']);n=len(hist)
                if n:
                    live=np.array([i for i,z in enumerate(hist) if not z['terminal']],int)
                    queries=[e['source']]+[hist[i]['next'] for i in live]+[e['next']]
                    r=ar.read(queries,hist,errors,keys,'episode_path',cfg,ad)
                    reward=np.array([z['feedback'] for z in hist])@g
                    values=reward.copy();pre_values=values.copy()
                    for _ in range(cfg['depth']-1):
                        pre_values=values.copy();values=reward.copy()
                        values[live]+=cfg['discount']*(r['pooled'][1:1+len(live)]@pre_values).max(-1)
                    q=r['pooled'][0]@values;qerr=max(qerr,float(np.max(np.abs(q-row['q']))))
                    forecast=r['distribution'][:,0,a,1:]@values
                    immediate=r['distribution'][:,0,a,1:]@reward
                    y=float(np.dot(e['feedback'],g))
                    target=y+(0 if e['terminal'] else cfg['discount']*float((r['pooled'][-1]@pre_values).max()))
                    value_error=(forecast-target)**2
                    immediate_error=(immediate-y)**2
                    factual=np.array(row['detail']['outcome_score']['error'])
                    w=r['allocation'][0,a];t=r['temporal_allocation'][0,a]
                else:
                    target=float(np.dot(e['feedback'],g));forecast=np.zeros(21)
                    value_error=np.full(21,target*target);immediate_error=value_error.copy()
                    factual=np.array(row['detail']['outcome_score']['error']);w=np.ones(21)/21;t=np.ones(3)/3
                scores={name:dict(mixed=float(w@v),full_scope_same_time=float(t@v[:3])) for name,v in [('factual',factual),('immediate',immediate_error),('value',value_error)]}
                output.append(dict(seed=seed,episode=row['episode'],step=row['step'],action=a,terminal=e['terminal'],forecast_before_memory_size=n,target=target,forecast=forecast.tolist(),scores=scores))
                hist.append(e)
                for key,field in [('joint','score'),('outcome','outcome_score'),('mean','mean_score')]:errors[key].append(row['detail'][field]['error'])
                keys.append(row['detail']['profile_before'])
    assert len(output)==dc['records'] and qerr<4e-5
    summary={}
    for step in (0,1):
        rs=[r for r in output if r['step']==step]
        summary[str(step)]=dict(records=len(rs),factual_favors_shared_but_value_favors_full=sum(r['scores']['factual']['mixed']<r['scores']['factual']['full_scope_same_time']-1e-9 and r['scores']['value']['mixed']>r['scores']['value']['full_scope_same_time']+1e-9 for r in rs),
            mean_scores={k:{method:float(np.mean([r['scores'][k][method] for r in rs])) for method in ('mixed','full_scope_same_time')} for k in ('factual','immediate','value')})
    result=dict(summary=summary,rows=output,pins=pins,max_q_error=qerr,new_environment_calls=0,parameter_updates=0,limitation='Same actually selected actions and histories, fixed old critic. Not counterfactual policy returns, not an optimal critic, not proof of online improvement.')
    with (HERE/'diagnosis.json').open('x',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,indent=2)
    print(json.dumps({k:v for k,v in result.items() if k not in ('rows','pins')},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
