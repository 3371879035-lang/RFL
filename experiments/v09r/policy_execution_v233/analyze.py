"""Stored-data accounting and paired descriptive contrasts; no learner execution."""
import collections
import gzip
import hashlib
import json
import statistics
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
GROUPS=('Q-reference','temporal-AWR','temporal-AWR-sampled','temporal-Qpolicy-sampled','temporal-Qpolicy-open')
SEEDS=(317,331,337)

def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def mean(v):return statistics.mean(v)

def main():
    cap=HERE/'pilot_run1'
    assert read(cap/'exit.json')['exit_code']==0
    results={d:{s:read(cap/f'{d}_{s}/result.json') for s in SEEDS} for d in ('pursuit','generic')}
    pins=read(HERE/'input_pins.json')
    assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in pins.items())
    audit=[];summary={};total_steps=0;total_updates=0;eval_steps=0
    for domain,runs in results.items():
        summary[domain]={}
        for group in GROUPS:
            counts=collections.Counter();diagnostics=collections.defaultdict(list);final_diagnostics=collections.defaultdict(list)
            for seed,run in runs.items():
                assert read(cap/f'{domain}_{seed}/exit.json')['exit_code']==0
                assert all(pins.get(p)==h for p,h in run['loaded_sources']['physical'].items())
                assert len({run['initial'][g] for g in GROUPS if g!='Q-reference'})==1
                expected=213329 if group=='Q-reference' else 333666
                assert run['parameters'][group]==expected
                raw_count=0;purposes=collections.Counter();optimizer_count=0;episodes={};last={}
                hashes={};measured_labels=0
                for r in range(1,7):
                    path=cap/f'{domain}_{seed}/round{r:04d}_{group}.jsonl.gz'
                    hashes[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
                    n=0
                    with gzip.open(path,'rt',encoding='utf-8') as stream:
                        for line in stream:
                            event=json.loads(line)
                            if event.get('kind')=='round_log':
                                logs=event['events']
                                for log in logs:
                                    if log['kind']=='optimizer':
                                        optimizer_count+=1
                                        for k,v in log['parts'].items():
                                            diagnostics[k].append(v)
                                            if r==6:final_diagnostics[k].append(v)
                                    if log['kind']=='actual_pair':
                                        assert abs(mean(log['differences'])-log['delta'])<1e-12
                                    if log['kind']=='full_task_gate':
                                        assert (mean(log['differences'])>0)==log['passed']
                                continue
                            assert event['id']==f'{domain}/{seed}/{group}/{raw_count}'
                            assert event['action'] in event['source']['legal']
                            decision=event['decision'];probs=decision['probabilities']
                            assert len(probs)==16 and abs(sum(probs)-1)<1e-12 and all(x>=0 for x in probs)
                            assert decision['action']==event['action'] and decision['chosen_probability']==probs[event['action']]>0
                            assert all(probs[j]==0 for j in range(16) if j not in event['source']['legal'])
                            if decision['forced']:
                                assert event['purpose']=='trial' and probs[event['action']]==1.
                            elif group not in ('Q-reference','temporal-AWR'):
                                assert decision['rule']=='categorical'
                            if event['purpose']=='ordinary':
                                assert abs(decision['epsilon']-max(.1,.5-.4*raw_count/30000))<1e-12
                            assert len(event['recent'])<=3
                            key=event['episode']
                            if key in last:
                                prior=last[key]
                                assert not prior['terminal']
                                assert prior['next']==event['source']
                                token={k:prior['source'][k] for k in ('image_bits','vector')}
                                token['action']=prior['action']
                                assert event['recent']==(prior['recent']+[token])[-3:]
                            elif event['purpose']=='ordinary':
                                assert not event['recent']
                            last[key]=event
                            episodes[key]=episodes.get(key,0)+1
                            if event['terminal']:measured_labels+=episodes[key]
                            raw_count+=1;n+=1;purposes[event['purpose']]+=1
                    assert n==4096
                c=run['counts'][group]
                assert raw_count==24576==c['actual_steps']==run['memory_nodes'][group]
                assert optimizer_count==1536==c['ordinary_updates']+c['sleep_updates']
                assert measured_labels==c['actual_return_labels']
                if group.endswith('-open'):
                    assert c['student_tests']==0 and c['student_pass']==0 and c['gate_steps']==0
                assert purposes['ordinary']==c['ordinary_steps'] and purposes['trial']==c['trial_steps'] and purposes['gate']==c['gate_steps']
                counts.update(c);total_steps+=raw_count;total_updates+=optimizer_count
                audit.append(dict(domain=domain,seed=seed,group=group,raw_events=raw_count,optimizer_calls=optimizer_count,
                                  checked_action_distributions=raw_count,chronologically_checked_episodes=len(episodes),completed_return_labels=measured_labels,sha256=hashes))
            rounds={}
            for r in ('0','3','6'):
                vals=[runs[s]['evaluations'][r][group]['deploy'] for s in SEEDS]
                assert all(v['episodes']==64 for v in vals)
                for v in vals:
                    assert v['successes']==sum(int(x['success']) for x in v['rows'])
                    assert abs(v['mean_score']-mean(x['score'] for x in v['rows']))<1e-10
                    eval_steps+=sum(x['steps'] for x in v['rows'])
                rounds[r]=dict(scores=[v['mean_score'] for v in vals],mean_score=mean(v['mean_score'] for v in vals),
                               successes=sum(v['successes'] for v in vals),episodes=192,
                               mean_steps=mean(v['mean_steps'] for v in vals),
                               mean_pickups=mean(x['pickups'] for v in vals for x in v['rows']))
            stochastic=[runs[s]['evaluations']['6'][group]['greedy'] for s in SEEDS]
            eval_steps+=sum(x['steps'] for v in stochastic if not v.get('reused_deploy',False) for x in v['rows'])
            entropy=[]
            import math
            for s in SEEDS:
                actions=runs[s]['evaluations']['6'][group]['deploy']['actions'];z=sum(actions)
                entropy.append(-sum(a/z*math.log(a/z) for a in actions if a))
            summary[domain][group]=dict(rounds=rounds,counts=dict(counts),
                training_seconds=[runs[s]['training_seconds'][group] for s in SEEDS],
                final_greedy=dict(mean_score=mean(v['mean_score'] for v in stochastic),successes=sum(v['successes'] for v in stochastic),episodes=192),
                three_point_score_auc=mean((rounds['0']['scores'][j]+2*rounds['3']['scores'][j]+rounds['6']['scores'][j])/4 for j in range(3)),
                eval_action_entropy=entropy,
                optimizer_diagnostics={k:dict(mean=mean(v),final_round_mean=mean(final_diagnostics[k]),min=min(v),max=max(v)) for k,v in diagnostics.items()})
    contrasts={}
    for domain,groups in summary.items():
        contrasts[domain]={}
        for label,a,b in [('sampling_alignment','temporal-AWR-sampled','temporal-AWR'),
                          ('objective_alignment','temporal-Qpolicy-sampled','temporal-AWR-sampled'),
                          ('remove_second_veto','temporal-Qpolicy-open','temporal-Qpolicy-sampled'),
                          ('open_vs_original_Q','temporal-Qpolicy-open','Q-reference')]:
            final=[x-y for x,y in zip(groups[a]['rounds']['6']['scores'],groups[b]['rounds']['6']['scores'])]
            baseline=[x-y for x,y in zip(groups[a]['rounds']['0']['scores'],groups[b]['rounds']['0']['scores'])]
            contrasts[domain][label]=dict(a=a,b=b,paired_final=final,mean_final=mean(final),
                                         paired_change=[x-y for x,y in zip(final,baseline)],
                                         mean_change=mean(x-y for x,y in zip(final,baseline)))
    assert total_steps==737280 and total_updates==46080
    out=dict(version='v233',training_steps=total_steps,optimizer_calls=total_updates,evaluation_steps=eval_steps,
             elapsed_seconds=read(cap/'exit.json')['seconds'],independent_training_seeds=list(SEEDS),
             summaries=summary,contrasts=contrasts,
             caveats=['Three independent training seeds, descriptive comparisons only.',
                      'Reward-only mechanism comparison, not F0 or reward/punishment comparison.',
                      'New four groups are parameter matched; original Q reference is smaller.',
                      'Three-point AUC is a coarse score integral, not a dense learning curve.',
                      'Qpolicy uses expected-policy squared TD and expected-Q actor loss; remaining Huber V is auxiliary, not an action label.',
                      'Primary outcomes use each actual deployed policy; initial outcomes separate sampling changes from learning gains.',
                      'Open-vs-gated includes reallocation of removed gate/duplicate-candidate cost to ordinary learning.'])
    write(HERE/'result_summary.json',out)
    write(HERE/'stored_audit_result.json',dict(exit_code=0,records=total_steps,optimizer_logs=total_updates,
                                             pinned_files=len(pins),checks=audit,environment_reruns=0))
    print(json.dumps({d:{g:dict(initial=x['rounds']['0']['mean_score'],mid=x['rounds']['3']['mean_score'],
                               final=x['rounds']['6']['mean_score'],successes=x['rounds']['6']['successes'],
                               seeds=x['rounds']['6']['scores']) for g,x in v.items()} for d,v in summary.items()},indent=2))

if __name__=='__main__':main()
