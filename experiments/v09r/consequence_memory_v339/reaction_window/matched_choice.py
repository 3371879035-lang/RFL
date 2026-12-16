"""On identical reached sites and actually measured second actions, compare action choice, not timing discovery."""
from pathlib import Path
from collections import Counter
import gzip,json
E=Path(__file__).resolve().parent;R=E/'run2'
def utility(z,y,g):return -1 if z&~y else int(bool((y&~z)&g))
def main():
    sources=[];total=Counter()
    for i in range(8):
        c=Counter();past=[]
        with gzip.open(R/f'{i}.jsonl.gz','rt',encoding='utf8') as f:
            for e in map(json.loads,f):
                if e['event']=='issue':q=e['q'];g=q['goal']
                if e['event']=='path' and e['role']=='live' and e['ask']:
                    s=e['ask'];a,b=s['a'],s['b'];preds=[u for u in past if u[0]==a and u[1]==g]
                    scores={j:sum(utility(y[a],y[j],g) for aa,gg,y in preds)/(1+len(preds)) for j in range(4)}
                    no_context=max([a]+[j for j in range(4) if j!=a],key=scores.get)
                if e['event']!='learn':continue
                ys={int(k):z for k,z in e['ys'].items()};c.update(open=1,action_average_disagrees=int(b!=no_context),pooled_won=int(utility(ys[a],ys[no_context],g)>0),
                   pooled_harmed=int(utility(ys[a],ys[no_context],g)<0),pooled_switch=int(no_context!=a))
                if b!=a:
                    c['same_switched_sites']+=1
                    for j,y in ys.items():
                        if j==a:continue
                        c['uniform_alt_expected_won']+=int(utility(ys[a],y,g)>0)/3
                        c['uniform_alt_expected_harmed']+=int(utility(ys[a],y,g)<0)/3
                past.append((a,g,ys))
        sources.append(c);total.update(c)
    with (E/'matched_choice.json').open('x',encoding='utf8') as f:json.dump(dict(scope='exploratory, same histories and windows, no new live learner',total=total,source_order_0_to_7=sources),f,indent=2)
    print(total)
if __name__=='__main__':main()
