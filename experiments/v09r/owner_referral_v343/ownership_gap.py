"""Localize lost opportunities on sealed test forks, never return hindsight labels to a learner."""
from collections import Counter,defaultdict
from measure import E,R,read,save,evs,stats,lab
def source(i):
    pp={};out=defaultdict(dict);c=Counter();d=defaultdict(Counter);ex={};n=0
    for e in evs(R/f'{i}.jsonl.gz'):
        if e['ev']=='held_plan':pp[e['r']]=e
        elif e['ev']=='path' and e['phase']=='test':out[e['r']][e['rc']['b']]=e
    assert len(pp)==len(out)==768
    for r,p in pp.items():
        oo=out[r];base=oo[None];a=base['rc']['executed'];z=base['z']
        for b,v in oo.items():
            if b is None:continue
            same=a==v['rc']['executed'];changed=z!=v['z'];different_trace=base['tr']!=v['tr']
            if same:c.update(same_first_branches=1,same_first_different_terminal=changed,same_first_trace_changes=different_trace)
        attainable=any(z!=v['z'] and v['z']&z==z for v in oo.values())
        f=p['forecast']['D'];v=oo[f['b']];y=v['z'];actual=v['rc']['executed'];g=f['g']
        for arm in ('D','matched_random','D_candidate','D_always','R','O'):
            gg=p['forecast'][arm[0] if arm in ('R','O') else 'D']['g']
            b=p['msgs'][arm] if arm!='D_always' else f['b']
            if b is None:continue
            u=oo[b];same=a==u['rc']['executed'];st=stats(z,u['z'],gg,a,u['rc']['executed'])
            d[arm+('/same_first' if same else '/changed_first')].update(n=1,**st)
        if not attainable:continue
        n+=1
        if not(y!=z and y&z==z):
            key='nominee_same_first_no_gain' if actual==a else 'nominee_other_action_no_gain'
        elif lab(z,y,g)!=0:key='safe_gain_wrong_goal'
        elif p['msgs']['D_candidate'] is None:key='right_pair_not_endorsed'
        elif p['msgs']['D'] is None:key='right_pair_not_retained_whole'
        else:key='delivered_named_rescue'
        c[key]+=1
        if key not in ex:
            ex[key]=dict(source=i,root=r,nominal=p['pub'][1],actual_B=a,z=z,selected=f['b'],g=g,outcomes={str(b):[v['rc']['executed'],v['z']] for b,v in oo.items() if b is not None})
    assert sum(c[k] for k in ('nominee_same_first_no_gain','nominee_other_action_no_gain','safe_gain_wrong_goal','right_pair_not_endorsed','right_pair_not_retained_whole','delivered_named_rescue'))==n
    c['possible_roots']=n;return dict(i=i,counts=c,conditional=d,examples=ex)
def main():
    ss=[source(i) for i in range(8)];p=Counter();d=defaultdict(Counter)
    for s in ss:
        p.update(s['counts'])
        for k,c in s['conditional'].items():d[k].update(c)
    s=read(E/'results.json')['pooled'];assert p['possible_roots']==s['scope']['can_gain'] and p['delivered_named_rescue']==s['arm/D']['rescue']
    save(E/'ownership_gap.json',dict(pooled=p,conditional=d,sources=ss));print('opportunities',dict(p));print('same-issued actual results',{k:[v['n'],v['rescue'],v['harm']] for k,v in d.items() if k.split('/')[0] in ('D','matched_random')})
if __name__=='__main__':main()

