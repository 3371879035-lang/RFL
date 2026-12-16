"""Use sealed trial evidence to follow previously issued hypotheses all the way to later action."""
from collections import Counter
from pathlib import Path
import sys,json,csv,gzip
from math import comb
E=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
def main():
    o=read(E/'results.json');pp=o['pooled'];chains=[];source=[]
    for s in o['sources']:
        i=s['source'];sc=s['score']; nom={};rules={};stage={};stamps={};inherited={}
        with gzip.open(E/'run1'/f'{i}.jsonl.gz','rt',encoding='utf8') as f:
            for e in map(json.loads,f):
                t=e['event'];m=e.get('arm');c=e.get('ep')
                if t=='issued':
                    for h in e['nodes']:rules[h['id']]=h
                    stage[m,c]=e['fresh']
                if t=='nominate':nom[m,c]=e
                if t=='inherit':inherited[m,c]=e
        for row in s['choices']:
            c=row['cycle'];m=row['arm'];u=row['nominated']['rules']
            if not u or not row['old_not_reissued'] or row['winner']!='draft':continue
            u=u[0];h=rules[u];stats=next(q for q in nom[m,c]['comparison'] if q['h']==u)
            switched_later=[k for k in range(c+1,9) if u not in inherited[m,k]['kept']['rules']]
            x=dict(source=i,world=s['world'],arm=m,cycle=c,rule=u,first_block=h['born'],source_action=h['src'],target_action=h['dst'],
                   support=h['witness_for'],counterexample=h['witness_against'],scope_coverage_of_216=stats['coverage'],
                   receipt_order=['equal','trade','switch_better','stay_better'],relevant_outside=stats['counts'][0],relevant_inside=stats['counts'][1],
                   current_against_draft_and_neural=row['gains'],next_leaves_at=switched_later[0] if switched_later else None,
                   switch_only_held=row['separate_rule_held'],final_active=u in inherited[m,8]['kept']['rules'])
            chains.append(x)
        s0={'source':i,'world':s['world']}
        for m in ('flat','context'):
            c0=sc['ask_results'][m];c1=sc['same_questions_yield'][m];c2=sc['frozen_forecast'][m];s0.update({m+'_paid':sc['ask'][m]['bought'],m+'_paid_strict':c0.get('strict',0),
                m+'_frozen_common_budget':c1['draws'],m+'_common_expected_context_minus_flat':c1['context_expected_strict']-c1['flat_expected_strict'],
                m+'_same_question_brier_context_minus_flat':(c2['context_brier_sum']-c2['flat_brier_sum'])/c2['n']})
        for m in ('online','start_policy','half_full','flat_fresh','flat_full','context_fresh','context_full','context_net','flat_net'):
            s0[m+'_raw_both']=sc['raw'][m]['both']
        source.append(s0)
    with (E/'recall_chains.json').open('x',encoding='utf8') as f:json.dump(chains,f,indent=2,ensure_ascii=False)
    with (E/'source_comparisons.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(source[0]));w.writeheader();w.writerows(source)
    for k in ('ask','ask_results','ask_by_side','branch_cost','same_questions_yield','frozen_forecast','nominate','inherit','retained','rule_firing','nominated_rule_diagnostic','physical','charged','verified'):
        print(k,json.dumps(pp[k],ensure_ascii=False))
    print('raw',{m:c['both'] for m,c in pp['raw'].items()},'installed',{m:c['both'] for m,c in pp['installed'].items()})
    print('by_source_delta',[(s['source'],round(s['context_common_expected_context_minus_flat'],2),s['context_full_raw_both']-s['context_fresh_raw_both']) for s in source])
    print('old winners',len(chains),'first examples',chains[:2])
if __name__=='__main__':main()
