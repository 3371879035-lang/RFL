"""Summarise independently reconstructed outcomes. Unit is an original episode; branches/repeated shocks are paired, not N."""
from pathlib import Path
from collections import defaultdict,Counter
import json,gzip,numpy as np,csv,sys
P=Path(__file__).resolve().parent
def j(p):return json.loads(p.read_bytes())
def records(p):
 with gzip.open(p,'rt',encoding='utf8') as f:
  for s in f:yield json.loads(s)
def compare(v,b):
 d=np.asarray(v)-np.asarray(b);return dict(mean=float(d.mean()),better=int(sum(d>1e-9)),worse=int(sum(d< -1e-9)),tied=int(sum(np.abs(d)<=1e-9)))
def dataset(roots,normal):
 n=len(roots);nc=len(normal);modes=list(roots[0]['deltas']);d={role:np.array([v['deltas'][role] for v in roots]) for role in modes};d['exact_uniform']=np.array([r['uniform_gain'] for r in roots]);d['no_revision']=np.zeros(n);d['trial_elected']=np.array([0 if r['selected_proc']=='never' else r['deltas'][r['selected_proc']] for r in roots])
 initials=np.array([r['avg'][0] for r in roots])
 result={'failures':n,'ordinary_roots':nc,'success':nc-n,'outcomes':{role:dict(mean_gain=float(x.mean()),mean=float((x+initials).mean()),changed_vs_original=compare(x,0),vs_uniform=compare(x,d['exact_uniform'])) for role,x in d.items()},'learned_minus':{role:compare(d['learned'],x) for role,x in d.items()},'uniform_minus':{role:compare(d['exact_uniform'],x) for role,x in d.items()},'original':float(initials.mean())}
 result['all_factual']={a:np.asarray([r['cmp'][a][:2] for r in normal]).mean(0).tolist() for a in normal[0]['cmp']};result['external_deltas']={a:compare([r['cmp']['retained'][0] for r in normal],[r['cmp'][a][0] for r in normal]) for a in normal[0]['cmp']}
 result['stages']={'questions':dict(Counter(r['learn_question'] for r in roots)),'keep_type':dict(Counter(r['learn_adopt'] for r in roots)),'last_test_changes_keep':sum(r['kept']['learned']!=r['pre']['learned'] for r in roots),'first_changed_nominee':sum(r['nom']['learned']!=r['nom']['confirm_only'] for r in roots),'first_changed_keeper':sum(r['kept']['learned']!=r['kept']['confirm_only'] for r in roots),'any_q_changes_which':sum(r['question_policies']>1 for r in roots),'any_q_changes_value':sum(r['informative_values']>1 for r in roots),'same_first_observed_utility':sum(r['trial_y'][0][r['pairs'][r['qs']['learned']][0]]==r['trial_y'][0][r['pairs'][r['qs']['learned']][1]] for r in roots),'physical_changes_vs_unread_on_deploy':sum(r['vslearn_phys']['unread'] for r in roots),'held_deployments':sum(r['held'] for r in roots),'actual_changed_action_traces':{a:sum(r['phys'][a] for r in roots) for a in modes},'all_pair_hindsight_ceiling':float(np.mean([r['hindsight_ceiling'] for r in roots]))}
 result['generated']={'generated_final':sum(r['plans'][r['kept']['learned']]==r['plans'][6] for r in roots),'generated_nomination':sum(r['plans'][r['nom']['learned']]==r['plans'][6] for r in roots),'new_vs_same_early_off':compare([r['gen_gain'] for r in roots],0.),'generated_actual_actions_differ_from_off':sum(r['gen_phys'] for r in roots),'nonadditive_held':sum(abs(r['interaction'])>1e-9 for r in roots),'generated_policies':len(set(r['gen_id'] for r in roots))}
 result['personal_cost_steps']={role:float(np.mean([r['logical'][role] for r in roots])) for role in modes};result['elected_frequencies']=dict(Counter(r['selected_proc'] for r in roots));return result
def main():
 base=P/sys.argv[1];OUT=P/sys.argv[2];OUT.mkdir();a=j(base/'evidence.json');n=[r for r in records(base/'all_episodes.jsonl.gz') if r['ph']=='blind'];z=[r for r in records(base/'independent_cases.jsonl.gz') if r['ph']=='blind'];ids=sorted(set(r['source'] for r in n))
 result=dataset(z,n);result['bytrack']={k:dataset([r for r in z if r['k']==k],[r for r in n if r['k']==k]) for k in 'UT'};result['bysource']={str(i):dataset([r for r in z if r['source']==i],[r for r in n if r['source']==i]) for i in ids}
 info={'summary':{k:v for k,v in a.items() if k!='panels_info'},'eligible':dict(Counter(r['ph'] for r in a['panels_info'])),'discovery_paid':sum(r['probes'] for r in a['panels_info']),'ordinary_probe_count':sum(r['ordinary'] for r in a['panels_info']),'independent_review_count':sum(r['review'] for r in a['panels_info'])}
 with (OUT/'by_source.csv').open('x',encoding='utf-8-sig',newline='') as f:
  wr=csv.writer(f);wr.writerow(['source','ordinary','failure','gain','vs_uniform','vs_confirm_only','vs_unread','retained_minus_public','retained_minus_ordinary','possible_question_matters'])
  for i in ids:
   v=result['bysource'][str(i)];wr.writerow([i,v['ordinary_roots'],v['failures'],v['outcomes']['learned']['mean_gain'],*[v['learned_minus'][n]['mean'] for n in ('exact_uniform','confirm_only','unread')],v['external_deltas']['public']['mean'],v['external_deltas']['ordinary_only']['mean'],v['stages']['any_q_changes_value']])
 with (OUT/'mechanism.json').open('x',encoding='utf8') as f:json.dump(dict(result=result,training=info),f,separators=(',',':'))
 print('Practice',info['summary']['waves'],'waves;',len(n),'blind ordinary;',len(z),'failed; learned minus random/uniform/confirm only/unread:',[result['learned_minus'][k] for k in ('random','exact_uniform','confirm_only','unread')])
if __name__=='__main__':main()

