"""What did a wrong alarm get wrong? Frozen, one-shot policies on already-paid natural alternatives."""
from collections import Counter,defaultdict
import json,csv
from review340 import E,R,C,events,read,Weights,dg
def cases(i):
    dec={};fit={};data=defaultdict(Counter);examples={};pros={'served','draft','half_draft','warm'}
    for e in events(R/f'{i}.jsonl.gz'):
        if e['event']=='origin':w=Weights(i,*e['scale'])
        if e['event']=='freeze':fit=e['models']
        if e['event']=='path' and e['phase']=='held' and e['role'] in pros:dec[e['role'],e['root']]=e['choice'],e['Z']
        if e['event']!='field_answer':continue
        r=e['root'];z=e['z'];ss=e['sites'];ys=e['ys'];pos={s['t']:j for j,s in enumerate(ss)}
        for role in ('served','draft'):
            c=data[role];m=fit[role];chosen,y=dec[role,r]
            if not m:continue
            preds=[w.get(m,s) for s in ss];trigs=[j for j,p in enumerate(preds) if p['adv']>0]
            good=[dg(z,yy[p['b']],p['g'])>0 for p,yy in zip(preds,ys)]
            anysafe=any(any(dg(z,yy[b],g)>0 for b in range(4) for g in (1,2)) for yy in ys)
            c.update(anysafe=int(anysafe),no_correct_proposed_move_anywhere=int(anysafe and not any(good)),some_proposed_move_would_work=int(any(good)))
            if not chosen:
                assert not trigs;c['passed_possible_head_rescue']+=int(any(good));continue
            j=trigs[0];assert chosen['t']==ss[j]['t'];g,b=chosen['g'],chosen['b'];xx=ss[j]['x'];benefit=dg(z,y,g)
            c['alarms']+=1
            if z&g:reason='native_keeps_target'
            elif benefit>0:reason='target_saved'
            elif any(dg(z,ys[j][a],g)>0 for a in range(4)):reason='target_savable_here_wrong_move'
            elif any(any(dg(z,other[a],g)>0 for a in range(4)) for other in ys):reason='target_savable_at_other_time_only'
            else:reason='target_really_lost_no_single_safe_rescue'
            c[reason]+=1;c['risk_sum_at_alarm']+=preds[j]['risk'];c['rescue_sum_at_alarm']+=preds[j]['rescue'];c['harm_sum_at_alarm']+=preds[j]['harm']
            c['risk_events']+=int(not z&g);c['rescue_events']+=int(benefit>0);c['harm_events']+=int(benefit<0)
            c['already_had_a_good_move_but_timing_missed']+=int(any(good) and not benefit>0)
            if len(trigs)>1:
                j2=trigs[1];p2=preds[j2];later=dg(z,ys[j2][p2['b']],p2['g']);c['has_another_later_alarm']+=1
            else:later=0
            c['actual_now_better_than_skip_first']+=int(benefit>later);c['actual_now_worse_than_skip_first']+=int(benefit<later);c['actual_same_as_skip_first']+=int(benefit==later)
            if role=='served' and benefit!=0:
                key='rescued' if benefit>0 else 'harm'
                w0,z0=dec['warm',r];hh,z2=dec['half_draft',r]
                if key not in examples and (z0!=y or z2!=y):
                    examples[key]=dict(source=i,root=r,served_model=m,t=chosen['t'],goal=g,
                            current_heat=xx[1],time_to_due=xx[3],native_action=chosen['a'],chosen_action=b,
                            native=z,served=y,all_four=ys[j],predicted={k:chosen['pred'][k] for k in ('risk','rescue','harm','wait')},
                            warm=None if w0 is None else {k:w0[k] for k in ('t','g','b')},warm_outcome=z0,
                            half=None if hh is None else {k:hh[k] for k in ('t','g','b')},half_outcome=z2)
    return dict(i=i,arms=data,examples=examples)
def main():
    assert read(E/'results.json')['native']['complete'];rr=[cases(i) for i in range(8)];tot=defaultdict(Counter)
    for s in rr:
        for m,c in s['arms'].items():tot[m].update(c)
    with (E/'first_alarm.json').open('x',encoding='utf8') as f:json.dump(dict(scope='exploratory, no new collection or selection; different later hypotheses can name different goals',total=tot,sources=rr),f,indent=2,ensure_ascii=False)
    ds=read(E/'results.json');rows=[]
    for s in ds['sources']:
        i=s['source'];st=s['stats'];ce=st['ceilings']['all'];new=dict(source=i,world=s['world'],possible=ce['can_rescue'],possible_with_suggested_move=ce['roots_model_move_would_work_at_some_time'])
        for m in ('served','draft','yoke_smart','yoke_random','ordinary'):
            c=st['outcomes'][m]
            for k in ('actions','strict_gain','harmed_any','at_rescuable_time'):new[m+'_'+k]=c.get(k,0)
        rows.append(new)
    with (E/'sources.csv').open('x',newline='',encoding='utf-8-sig') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
    print('first-alarm diagnosis',dict(tot))
if __name__=='__main__':main()
