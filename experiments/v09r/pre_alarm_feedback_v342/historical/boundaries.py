"""Descriptive decomposition of fixed no-earlier-slot and potential costly trade cases. No simulations."""
from pathlib import Path
from collections import Counter
import json,gzip
E=Path(__file__).resolve().parent
def main():
    result=json.loads((E/'results.json').read_bytes());tot=Counter();src=[]
    for s in result['sources']:
        c=Counter();trial=[];seen=set()
        def close(q,trial):
            r=str(q['r']);case=s['cases'][r];new=any(y&q['g'] for y in trial);safe=bool(case['sol'])
            if not q['sites']:
                c['no_site_alarm_tick1' if q['t0']==1 else 'no_site_other_ticks']+=1
                if q['t0']>=2:c['no_slot_with_at_least_one_intermediate_tick']+=1
            elif not safe:c['target_only_with_trade' if new else 'no_early_move_achieved_named_target']+=1
            if safe:c['safe_rescue']+=1
            seen.add(r)
        last=None
        with gzip.open(E/'run1'/f"{s['i']}.jsonl.gz",'rt',encoding='utf8') as f:
            for line in f:
                e=json.loads(line)
                if e['ev']=='commit':
                    if last is not None:close(last,trial)
                    last=e;trial=[]
                else:assert e['r']==last['r'];trial.append(e['y'])
            if last is not None:close(last,trial)
        assert seen==set(s['cases']) and c['target_only_with_trade']+c['no_early_move_achieved_named_target']==s['stats']['eligible_no_solution']
        tot.update(c);src.append(dict(i=s['i'],counts=c))
    with (E/'boundaries.json').open('x',encoding='utf8') as f:json.dump(dict(total=tot,sources=src),f,indent=2)
    print(dict(tot))
if __name__=='__main__':main()
