from pathlib import Path
import csv,json
from collections import Counter,defaultdict
D=Path(__file__).resolve().parent/'report'
def rows(k):
    with (D/(k+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        data=list(csv.DictReader(f))
    for r in data:
        for k,x in r.items():
            if k not in ('history','method','when','policy','against'):
                r[k]=float(x) if k in ('q','share_disagrees') else int(x)
    return data
def groups(data,cols):
    d=defaultdict(list)
    for r in data:d[tuple(r[k] for k in cols)].append(r)
    return d
def sums(rr,cols):return {k:sum(z[k] for z in rr) for k in cols}
def dump(name,D0):
    with (D/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=D0[0]);w.writeheader();w.writerows(D0)
def main():
    p,q,y,x,t=[rows(s) for s in ('p','q','cmp','diagnosis','confirm')]
    assert len(q)==8*8*2*4*18 and len(t)==8*8*2*4*2
    totals=[]
    for keys,z in groups(p,['history','method','when','policy']).items():
        hist,m,when,pol=keys;t0={j:k for j,k in zip(('history','method','when','policy'),keys)}
        scan=[v for v in x if (v['history'],v['method'],v['when'])==keys[:3]]
        t0.update(**sums(z,['tasks','improved','worsened','different','vsG','vsZ','timely','intact','both','deployed_steps']),
            **sums(scan,['queries','practice_prefixes','extra_steps','charged_extra_steps','in_flight_steps']),changed_whole=sum(v['choice']!=0 for v in z))
        zz=[v for v in t if (v['history'],v['method'],v['when'])==keys[:3]]
        if pol=='confirmed':t0.update(confirm_steps=sum(v['pair_steps'] for v in zz),confirm_episodes=sum(v['pair_episodes'] for v in zz))
        else:t0.update(confirm_steps=0,confirm_episodes=0)
        t0['acquisition_plus_confirm_steps']=t0['practice_prefixes']+t0['charged_extra_steps']+t0['confirm_steps']
        totals.append(t0)
    dump('whole',totals)
    evidence=[]
    for keys,z in groups(q,['history','method']).items():
        hr,m=keys;zz=[v for v in x if v['history']==hr and v['method']==m and v['when']=='n18']
        c=[v for v in t if v['history']==hr and v['method']==m and v['when']=='n18']
        evidence.append(dict(history=hr,method=m,questions=len(z),**sums(z,['disputed','nonneutral','actionable_feedback','extra_steps','same_random','same_dispute','same_static']),
            updates_changing_whole=sum(v['whole_after']!=v['whole_before'] for v in z),nominal_candidates=sum(v['candidates'] for v in zz),
            distinct_on_questions=sum(v['observed_patterns'] for v in zz),distinct_on_whole_ask_pool=sum(v['pool_patterns'] for v in zz),
            selected_has_question_twins=sum(v['twins']>0 for v in zz),twins_differ_later_action=sum(v['try_twins_differ_blind_actions'] for v in zz),
            twins_differ_later_net=sum(v['try_twins_differ_blind_net'] for v in zz),
            twins_even_on_whole_pool=sum(v['pool_twins']>0 for v in zz),pool_twins_differ_later_net=sum(v['pool_twins_differ_blind_net'] for v in zz),
            best_after_seeing_blind=sum(v['blind_oracle_best'] for v in zz),within_twin_headroom=sum(v['best_blind_within_ask_twins']-v['chosen_blind'] for v in zz),
            outside_twin_headroom=sum(v['blind_oracle_best']-v['best_blind_within_ask_twins'] for v in zz),
            positive_confirm=sum(v['vsG']>0 for v in c),negative_confirm=sum(v['vsG']<0 for v in c),zero_confirm=sum(v['vsG']==0 for v in c),
            proposals=sum(v['proposed']!=0 for v in c),identical_actions_in_confirm=sum(v['different']==0 for v in c),
            confirm_net=sum(v['vsG'] for v in c),confirmation_tasks=sum(v['tasks'] for v in c)))
    dump('evidence',evidence)
    comp=[];source=[]
    for keys,zz in groups(y,['history','when','policy','against']).items():
        q0=dict(zip(('history','when','policy','against'),keys));by=[sum(v['net'] for v in zz if v['source']==i) for i in range(8)]
        comp.append(dict(**q0,**sums(zz,['net','changed','better','worse']),lineage_wins=sum(n>0 for n in by),ties=by.count(0),losses=sum(n<0 for n in by),
            by_source=' '.join(map(str,by))))
        source.extend([dict(**q0,source=i,net=d) for i,d in enumerate(by)])
    dump('paired',comp);dump('sources',source)
    examples=[]
    for (hr,i,b),z in groups([rr for rr in q if rr['method']=='active'],['history','source','bout']).items():
        for j,row in enumerate(z):
            if row['same_static']==0:
                earlier=[v for v in z[:j] if v['actionable_feedback']]
                assert earlier
                s=next(v for v in q if (v['history'],v['source'],v['bout'],v['round'],v['method'])==(hr,i,b,row['round'],'static'))
                examples.append(dict(history=hr,source=i,bout=b,previous=earlier[-1],different_next=row,static=s))
                break
    (D/'adaptive_examples.json').write_text(json.dumps(examples,indent=1),encoding='utf-8')
if __name__=='__main__':main()
