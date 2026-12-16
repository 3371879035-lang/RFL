import sys,gzip,json,hashlib,csv
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
E=Path(__file__).resolve().parent;P=E.parent;R=E/'run1'
sys.path.insert(0,str(P))
from review338 import events,read,mask,rel,stat,change,input_at,digest
def main():
    ex=read(R/'exit.json');st=read(R/'start.json');assert ex['complete']
    for path,h in st['pins'].items():assert hashlib.sha256((P.parents[2]/path).read_bytes()).hexdigest()==h
    with np.load(P.parent/'path_feedback_v337'/'run1'/'scale.npz') as f:mu,sd=f['center'],f['scale']
    out={};counts=Counter()
    for i in ex['sources']:
        pa={};site={};ret={};obs=Counter()
        for seq,e in enumerate(events(R/f'{i}.jsonl.gz')):
            assert seq==e['seq'];ev=e['event']
            if ev=='origin':org=e;assert e['entries']==st['eligible'][str(i)]
            if ev=='path':
                k=e['phase'],e['k'],e['arm'],e['root'];tr=e['trace']
                assert mask(tr)==e['Z'] and k not in pa;pa[k]=(e['Z'],digest(tr));latest=(k,tr);obs.update(episodes=1,steps=len(tr))
            if ev=='choice':
                k=e['phase'],e['k'],e['arm'],e['root'];s=e['site'];site[k]=s;assert latest[0]==k
                if s:assert input_at(latest[1],s['t'])==s['x'] and latest[1][s['t']]['at']['action']==s['actions'][s['d']]
            if ev=='retain':ret[e['j']]=e['verdict']
            if ev=='end':assert obs==e['counts'];counts.update(obs)
        banks=org['banks']
        for j,ent in enumerate(org['entries']):
            rule=ent['rule'];table=defaultdict(Counter);comps=defaultdict(Counter);elig=Counter();egs={}
            tp=[pa['trial',j,'now',r][0] for r in banks['trial']];tc=[pa['trial',j,'now_h',r][0] for r in banks['trial']]
            vv='draft' if tp!=tc and all(not o&~a for o,a in zip(tp,tc)) else 'current'
            assert vv==ret[j]['role'] and ret[j]['profiles']==dict(current=tp,draft=tc)
            for o,a in zip(tp,tc):change(comps['trial_now_to_now_h'],o,a)
            for r in banks['held']:
                rr={m:pa['held',j,m,r] for m in ('old','old_h','now','now_h','any','selected')}
                assert rr['selected']==rr['now_h' if vv=='draft' else 'now']
                for m,q in rr.items():stat(table[m],q[0])
                stat(table['actual_served_reference'],pa['held',None,'anchor',r][0])
                for m,n in [('old','old_h'),('now','now_h'),('now','any'),('now','selected')]:
                    change(comps[m+'->'+n],rr[m][0],rr[n][0])
                ss={m:site['held',j,m,r] for m in rr};s=ss['now']
                if s is None:assert all(v is None for v in ss.values()) and len(set(rr.values()))==1;continue
                ids=s['actions'];t=s['t'];assert all(u['x']==s['x'] and u['actions']==ids and u['t']==t for u in ss.values())
                inside=np.tanh((np.array(s['x'])-mu)/sd)@rule['w']>=rule['cut'];eligible={}
                for base,bh in [('old','old_h'),('now','now_h')]:
                    a0=ids[ss[base]['d']];applies=a0==rule['src'] and rule['dst'] in ids
                    expected=rule['dst'] if applies and inside else a0
                    assert ids[ss[bh]['d']]==expected
                    if a0==expected:assert rr[base]==rr[bh]
                    eligible[base]=bool(applies and inside);elig[base+'_condition_fired']+=int(eligible[base])
                    if base=='now':
                        assert ids[ss['any']['d']]==(rule['dst'] if applies else a0)
                        if applies:
                            sel='inside' if inside else 'outside'
                            o,n=rr['now'][0],rr['any'][0];change(comps['unconditional_switch_'+sel],o,n)
                            d=rel(n,o)
                            if d:egs.setdefault(sel+('_gain' if d>0 else '_loss'),dict(root=r,t=t,src=a0,dst=rule['dst'],before=o,after=n))
                elig['fired_both_parents']+=int(all(eligible.values()));elig['disputed_sites']+=1
            out[str(i)+'_'+ent['m']]=dict(arm=ent['m'],source=i,decision=vv,old=ent['old'],new=ent['now'],id=ent['rid'],opportunities=elig,comparisons=comps,held=table,examples=egs)
    assert counts==ex['counts'] and counts['episodes']==st['projected']
    with (E/'results.json').open('x',encoding='utf8') as f:json.dump(dict(native=ex,results=out),f,indent=2,ensure_ascii=False);f.write('\n')
    print([(k,q['decision'],dict(q['opportunities']),{n:v['both'] for n,v in q['held'].items()}) for k,q in out.items()])
if __name__=='__main__':main()
