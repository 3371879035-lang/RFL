"""Post hoc description of blind refusals only. No environment, retraining or new threshold."""
import bisect
import gzip
import json
import sys
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

E=Path(__file__).resolve().parent
sys.path.insert(0,str(E.parent/'revisable_proposal_v355'))
from analyze355 import effect,read,value

def line(i):
    stats={a:Counter() for a in ('send','decline')}
    scores,groups={-1:[],1:[]},defaultdict(Counter)
    pending={}
    arm='T'+str(read(E/'contract.json')['stages'][-1])
    def finish():
        for r,(g,b,send,prob,ob) in pending.items():
            y=effect(obs[r,None],obs[r,(1,b)],g)
            z=stats['send' if send else 'decline']
            z.update(n=1,safe=int(y==1),harm=int(y==-1),p_safe=prob[2],p_harm=prob[0])
            if not send:
                if y:
                    scores[y].append(value(prob))
                groups[ob][y]+=1
    blind=False
    with gzip.open(E/'run1'/f'{i}.jsonl.gz','rt',encoding='utf8') as f:
        # Only parse the blind portion. Prefix fields are "ev", then "ph" in the original logger.
        for s in f:
            if not blind:
                if '"blind_near"' not in s[:150]:
                    continue
                blind=True
            rec=json.loads(s)
            typ=rec['ev']
            if typ=='open':
                finish()
                pending,obs={},{}
                op=rec
                at0={r:j for j,r in enumerate(rec['ids'])}
            elif typ=='arrive':
                ar=rec
                at1={r:j for j,r in enumerate(rec['ids'])}
            elif typ=='seal':
                for j,r in enumerate(rec['ids']):
                    k,q=at0[r],at1[r]
                    b=rec['offers'][arm][j]
                    # Source already separate. Equality of the two full public observations
                    # plus goal/origin/fixed offer implies equality of the learner-visible input.
                    o=json.dumps([op['op'][k],ar['obs'][q],op['goal'][k],ar['cohort'][q],ar['fixed'][q],
                                  rec['reference'][j],rec['I'][j],rec['C'][j],b],separators=(',',':'))
                    pending[r]=(op['goal'][k],b,rec['chosen'][arm][j],rec['prob'][arm][j],o)
            elif typ=='path' and rec['r'] in pending:
                act=rec['slot']
                if act is None or act==[1,pending[rec['r']][1]]:
                    obs[rec['r'],None if act is None else tuple(act)]=rec['z']
            elif typ=='end':
                finish()
    assert blind
    harms=sorted(scores[-1])
    denominator=len(scores[1])*len(harms)
    numerator=sum((bisect.bisect_left(harms,x)+bisect.bisect_right(harms,x))/2 for x in scores[1])
    mixed=[c for c in groups.values() if c[1] and c[-1]]
    return dict(i=i,stats=stats,rank=dict(concordance=numerator,pairs=denominator),
                exact_visible=dict(keys=len(groups),repeated=sum(c.total()>1 for c in groups.values()),
                    mixed_safe_harm=len(mixed),safe_in_mixed=sum(c[1] for c in mixed),
                    harm_in_mixed=sum(c[-1] for c in mixed)))

def main():
    d=read(E/'results.json')
    with ProcessPoolExecutor(max_workers=8) as p:
        src=list(p.map(line,range(8)))
    summed={a:sum((Counter(s['stats'][a]) for s in src),Counter()) for a in ('send','decline')}
    rank=sum((Counter(s['rank']) for s in src),Counter())
    vis=sum((Counter(s['exact_visible']) for s in src),Counter())
    t='T'+str(read(E/'contract.json')['stages'][-1])
    a=d['combined']['offer']['combined/'+t]
    assert summed['decline']['safe']==a['missed_by_use']
    assert summed['send']['safe']+summed['decline']['safe']==a['covered']
    assert summed['send']['harm']+summed['decline']['harm']==a['harm_if_sent']
    out=dict(scope='Post hoc description, within source, no threshold or policy selected.',stats=summed,
             within_source_decline_rescue_vs_harm_ranking=rank['concordance']/rank['pairs'],
             exact_visible=vis,sources=src)
    with (E/'declines.json').open('x',encoding='utf8') as f:
        json.dump(out,f,indent=2,allow_nan=False)
    print(summed,vis,out['within_source_decline_rescue_vs_harm_ranking'])

if __name__=='__main__':
    main()
