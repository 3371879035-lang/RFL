"""Exploratory measurement only: did terminal equality erase any *observed* difference in the onset of a goal loss?"""
from collections import Counter,defaultdict
from pathlib import Path
import sys,json
E=Path(__file__).resolve().parent;sys.path.insert(0,str(E.parent/'path_feedback_v337'))
from review337 import read,events,first,rel
def one(i):
    groups=defaultdict(Counter);sample=[];nodes={}
    for e in events(E/'run1'/f'{i}.jsonl.gz'):
        t=e['event']
        if t=='issued':
            for q in e['nodes']:nodes[q['id']]=q
        if t=='request':rq=e;paths={}
        if t=='path' and e['phase']=='practice':paths[e['root'],e['arm']]=e
        if t!='answer':continue
        r=e['root'];rec=e['ys']
        for m in e['buyers']:
            q=rq['focus'][m][str(r)]
            if not q:continue
            s=rq['sites'][str(r)];h=nodes[q['h']];acts=s['actions'];aa=[acts.index(h[k]) for k in ('src','dst')]
            p=[paths[r,('shared','closed','alt')[j]] for j in aa];tt=s['t'];c=groups[m];c['answered']+=1
            assert p[0]['Z']==rec[aa[0]] and p[1]['Z']==rec[aa[1]] and p[0]['trace'][:tt]==p[1]['trace'][:tt]
            if p[0]['Z']!=p[1]['Z']:continue
            c['equal_terminal']+=1
            # A lost goal at entry or one retained by both does not furnish evidence about time-to-loss.
            ix=[first(a['trace'],tt) for a in p];tim=[z[0] for z in ix];why=[z[1] for z in ix]
            active=[g for g in (0,1) if min(tim[0][g],tim[1][g])>=0]
            dif=[g for g in active if tim[0][g]!=tim[1][g]];mechan=[g for g in active if why[0][g]!=why[1][g]]
            c['had_postchoice_goal_loss']+=int(bool(active));c['different_first_loss_time']+=int(bool(dif));c['different_loss_manifestation']+=int(bool(mechan))
            c['different_time_or_manifestation']+=int(bool(dif or mechan));c['timeliness_time_changed']+=int(0 in dif);c['integrity_time_changed']+=int(1 in dif)
            if (dif or mechan) and not any(d['arm']==m for d in sample):
                sample.append(dict(source=i,arm=m,root=r,rule=q['h'],at=tt,action_before=h['src'],action_after=h['dst'],result=p[0]['Z'],
                                   first_loss_lags=tim,manifestations=why))
    return dict(source=i,groups=groups,first_examples=sample)
def main():
    rows=[one(i) for i in range(8)];agg=defaultdict(Counter)
    for s in rows:
        for m,c in s['groups'].items():agg[m].update(c)
    with (E/'process_evidence.json').open('x',encoding='utf8') as f:json.dump(dict(scope='post-run exploratory read of actual selected focal pairs; not training labels or new trials',totals=agg,sources=rows),f,ensure_ascii=False,indent=2)
    print(dict(agg))
if __name__=='__main__':main()
