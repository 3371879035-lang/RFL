"""Recompute every reported practice, proposal revision, action and cost from raw data."""
import csv
import gzip
import hashlib
import json
import math
import sys
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

E=Path(__file__).resolve().parent
ROOT=E.parents[2]
R=E/'run1'
sys.path.insert(0,str(E.parent/'own_proposal_trial_v354'))
from analyze354 import check_path,effect,physical,play,probs,preferred,read,value

C=read(E/'contract.json')
LAST=C['stages'][-1]
BASE=('X','F4','U4','Z')
TYPES=('R','RF','U','UF')
PAID=tuple(a+str(t) for t in C['stages'] for a in TYPES)
PLUS=('RFm','Um')
ARMS=('B','S','K','P',*BASE,*PAID,*PLUS,'retained')
KEEP=('S','K','P',*BASE,*(a+str(LAST) for a in TYPES))
CO=('defer','wait')

def positions(x,group):
    a=group['arrival']
    js=[j for j,c in enumerate(a['cohort']) if c>=0]
    expect=[a['ids'][j] for j in js]
    assert x['ids']==expect and len(x['reference'])==len(x['safe'])==len(js)
    for q,j in enumerate(js):
        k,c=a['nominal'][j],a['fixed'][j]
        p=x['safe'][q]
        assert len(p)==4 and all(0.<=v<=1. for v in p)
        assert x['reference'][q]==preferred(p,[z for z in range(4) if z!=k],c)
    return js,{r:j for j,r in enumerate(expect)}

def purchases(book,group):
    js,ix=positions(book,group)
    a=group['arrival']
    g=[(a['cohort'][j],group['goal'][group['index'][a['ids'][j]]]) for j in js]
    assert len(book['gain'])==len(book['base'])==len(js)
    for z in (*book['gain'],*book['base']):
        assert len(z)==4 and all(math.isfinite(p) and 0.<=p<=1. for p in z)
    used=[]
    selected={}
    for k in book['plan']:
        at,members=k['at'],k['sites']
        assert len(members) in (1,2) and at in members and len({g[q] for q in members})==1
        used.extend(members)
        assert k['b']==book['reference'][at]
        n=a['nominal'][js[at]]
        order=k['order']
        assert sorted(order)==[u for u in range(4) if u not in (n,k['b'])]
        assert k['favorite']==max(order,key=book['gain'][at].__getitem__)
        assert k['frozen']==max(order,key=book['base'][at].__getitem__)
        assert k['U'] in order and k['R']==(k['U'] if k['diffuse'] else k['favorite'])
        assert k['w']==(2/3 if k['R']==k['favorite'] else 2.)
        selected[book['ids'][at]]=k
    assert sorted(used)==list(range(len(js))) and len(selected)==len(book['plan'])
    return ix,selected

def evaluated(book,group):
    js,ix=positions(book,group)
    a=group['arrival']
    blind=group['ph'].startswith('blind')
    heads=PAID if blind else tuple(n+str(LAST) for n in TYPES)
    aff=BASE+heads
    assert set(book['offers'])==set(book['chosen'])==set(aff+(PLUS if blind else ()))
    assert set(book['prob'])==set(aff)
    assert set(book['grids'])=={'Z',*(h for h in heads if not h[1:].startswith('F'))}
    assert all(len(x)==len(js) for x in (*book['prob'].values(),*book['grids'].values(),
                                        *book['chosen'].values(),*book['offers'].values()))
    val={u:[value(probs(p)) for p in z] for u,z in book['prob'].items()}
    op=book['offers']
    for q,j in enumerate(js):
        k,b=a['nominal'][j],book['reference'][q]
        legal=[m for m in range(4) if m!=k]
        assert op['X'][q]==a['fixed'][j] and op['F4'][q]==op['U4'][q]==b
        for u,gr in book['grids'].items():
            assert len(gr[q])==4
            a0=preferred([probs(p)[2] for p in gr[q]],legal,b)
            assert op[u][q]==a0 and book['prob'][u][q]==gr[q][a0]
            if u!='Z':
                other=u[0]+'F'+u[1:]
                assert op[other][q]==b and book['prob'][other][q]==gr[q][b]
        assert all(book['chosen'][n][q]==(v[q]>0.) for n,v in val.items())
        if blind:
            assert op['RFm'][q]==b and op['Um'][q]==op['U'+str(LAST)][q]
    if blind:
        perm=book['perm']
        assert sorted(perm)==list(range(len(js)))
        for k in (0,1):
            sites=[j for j in perm if a['cohort'][js[j]]==k]
            n=sum(book['chosen']['R'+str(LAST)][j] for j in sites)
            for role,arm in (('RFm','RF'+str(LAST)),('Um','U'+str(LAST))):
                rank=sorted(sites,key=val[arm].__getitem__,reverse=True)[:n]
                assert set(rank)=={q for q in sites if book['chosen'][role][q]}
    else:
        assert book['perm'] is None
    return ix

def verify(i):
    stats=defaultdict(Counter)
    counts,valid=Counter(),Counter()
    paid={k:Counter() for k in 'RU'}
    seen,ex=set(),{}
    fits=[]
    origin=group=kept=end=None

    def close():
        nonlocal group
        if group is None:
            return None
        a,paths,book,ph=(group[k] for k in ('arrival','paths','book','ph'))
        assert set(paths)==set(a['ids'])
        labels={k:[0,0,0] for k in ('old','R','U')}
        for j,r in enumerate(a['ids']):
            k=group['index'][r]
            t,goal=group['slot'][k],group['goal'][k]
            n,co=a['nominal'][j],a['cohort'][j]
            assert goal in (1,2) and n==a['obs'][j][1]
            assert co==(0 if t==0 and group['planned'][k]<0 else 1 if t==1 and a['planned'][j]<0 else -1)
            facts=paths[r]
            base=facts[None]
            b0=group['select'].get(r)
            assert (b0 is not None)==(co>=0)
            if ph=='practice':
                plan=group['bought'].get(r)
                want={None}|({(1,plan[v]) for v in ('b','R','U')} if plan else set())
                assert set(facts)==want
                for v in 'RU':
                    paid[v].update(episodes=1,steps=len(base['tr']))
                if plan:
                    incumbent=facts[1,plan['b']]
                    y0=effect(base['z'],incumbent['z'],goal)
                    labels['old'][y0+1]+=1
                    for v in 'RU':
                        witness=facts[1,plan[v]]
                        a1=effect(base['z'],witness['z'],goal)
                        labels[v][a1+1]+=1
                        paid[v].update(episodes=2,steps=len(incumbent['tr'])+len(witness['tr']),requests=2,comparisons=1)
                        stats['practice/'+v].update(n=1,helped=int(a1==1),harm=int(a1==-1),
                            new_help=int(y0!=1 and a1==1),lost_help=int(y0==1 and a1!=1),
                            better=int(a1>y0),worse=int(a1<y0),path_change=int(physical(incumbent,witness)))
                continue
            S=play(t,group['planned'][k] if t==0 else a['planned'][j]) if t>=0 else None
            P=play(t,group['primary'][k] if t==0 else a['choice_P'][j]) if t>=0 else None
            h=group['older']
            K=None if origin['kept349']=='B' else (play(0,h[k]) if h is not None else P)
            assert not (b0 is not None and S is not None)
            arms={k:(1,book['offers'][k][b0]) if b0 is not None and v[b0] else S for k,v in book['chosen'].items()}
            arms.update(S=S,K=K,P=P,B=None)
            want=set(arms.values())
            extra={(1,z) for z in range(4) if z!=n} if ph.startswith('blind') and b0 is not None else set()
            assert set(facts)==want|extra
            u={k:effect(base['z'],facts[ref]['z'],goal) for k,ref in arms.items()}
            if ph.startswith('validation'):
                for name in KEEP:
                    valid[name]+=u[name]
                continue
            tier=ph.split('_')[-1]
            arms['retained']=arms[kept]
            u['retained']=u[kept]
            for k,key in arms.items():
                f=facts[key]
                stats[tier+'/'+k].update(n=1,sent=int(key is not None),net=u[k],vsS=u[k]-u['S'],
                    rescue=int(u[k]==1),harm=int(u[k]==-1),both=int(f['z']==3),timely=int(bool(f['z']&1)),
                    intact=int(bool(f['z']&2)),physical=int(physical(base,f)),new=int(b0 is not None and key is not None),
                    new_rescue=int(b0 is not None and u[k]==1),new_harm=int(b0 is not None and u[k]==-1))
            if b0 is not None:
                w={key[1]:effect(base['z'],facts[key]['z'],goal) for key in extra}
                prev=book['reference'][b0]
                q=sum(v==1 for v in w.values())
                c0=tier+'/support/'
                stats[c0+'all'].update(n=1,available=int(q>0),old_covered=int(w[prev]==1),
                    other_only=int(q>0 and w[prev]!=1),only_old=int(q==1 and w[prev]==1),
                    added=len(extra-want),added_steps=sum(len(facts[z]['tr']) for z in extra-want))
                stats[c0+CO[co]].update(n=1,available=int(q>0),old_covered=int(w[prev]==1))
                for name,v in book['offers'].items():
                    target=v[b0]
                    y=w[target]
                    use=book['chosen'][name][b0]
                    f=facts[1,target]
                    f0=facts[1,prev]
                    old_effect=w[prev]
                    stats[tier+'/proposal/'+name].update(n=1,available=int(q>0),covered=int(y==1),
                        offered_harm=int(y==-1),sent=int(use),used=int(use and y==1),harm_used=int(use and y==-1),
                        missed_proposal=int(q>0 and y!=1),missed_use=int(y==1 and not use),
                        net=y if use else 0)
                    stats[tier+'/revision/'+name].update(n=1,changed=int(target!=prev),
                        actual_path_changed=int(physical(f,f0)),better=int(y>old_effect),worse=int(y<old_effect),
                        gained_repair=int(y==1 and old_effect!=1),lost_repair=int(y!=1 and old_effect==1),
                        harm_to_repair=int(old_effect==-1 and y==1),repair_to_harm=int(old_effect==1 and y==-1))
                    if name in book['prob']:
                        p0=book['prob'][name][b0]
                        stats[tier+'/cal/'+name].update(n=1,brier=sum((p0[l]-int(l==y+1))**2 for l in range(3)),
                            predicted_repair=p0[2] if use else 0.,predicted_harm=p0[0] if use else 0.)
                for ar in ('R'+str(LAST),'U'+str(LAST)):
                    oz=book['offers']['Z'][b0]
                    z=book['offers'][ar][b0]
                    y,a0=w[z],w[oz]
                    stats[tier+'/vs_untrained/'+ar].update(n=1,changed=int(z!=oz),
                        gained_repair=int(y==1 and a0!=1),lost_repair=int(a0==1 and y!=1),
                        better=int(y>a0),worse=int(y<a0))
                rn='R'+str(LAST)
                z=book['offers'][rn][b0]
                if w[z]==1 and w[prev]!=1:
                    label='repair_recovered'
                elif w[z]!=1 and w[prev]==1:
                    label='repair_discarded'
                elif z!=prev and w[z]==-1 and book['chosen'][rn][b0]:
                    label='new_harm'
                else:
                    label=None
                if label and label not in ex:
                    ex[label]=dict(r=r,tier=tier,g=goal,co=CO[co],nominal=n,old=prev,proposed=z,
                        used=book['chosen'][rn][b0],base=base['z'],outcome=w,
                        result={key[1]:facts[key]['z'] for key in extra},
                        executed={key[1]:facts[key]['tr'][1][2] for key in extra})
            f='R'+str(LAST)
            pp=[(f,a0) for a0 in ('S','K','X','F4','U4','Z','RF'+str(LAST),'RFm','U'+str(LAST),'Um')]
            pp += [('U'+str(LAST),a0) for a0 in ('UF'+str(LAST),'F4','S')]+[('retained','F4'),('retained','S')]
            for ca,cb in pp:
                stats[tier+'/pair/'+ca+'-'+cb].update(n=1,better=int(u[ca]>u[cb]),worse=int(u[ca]<u[cb]),
                    net=u[ca]-u[cb],both=int(facts[arms[ca]]['z']==3)-int(facts[arms[cb]]['z']==3),
                    different=int(arms[ca]!=arms[cb]))
        if ph=='practice':
            for x in book['plan']:
                d=x['frozen']!=x['favorite']
                stats['practice/plans'].update(groups=1,different=int(x['R']!=x['U']),
                    shared=int(x['R']==x['U']),favorite_changed=int(d),bought_different_from_frozen=int(d and not x['diffuse']))
        group=None
        return labels

    with gzip.open(R/f'{i}.jsonl.gz','rt',encoding='utf-8') as f:
        for line in f:
            row=json.loads(line)
            e=row['ev']
            if e=='origin':
                assert origin is None
                origin=row
            elif e=='open':
                close()
                ids,ph=row['ids'],row['ph']
                assert not ph.startswith('blind') or kept is not None
                assert len(set(ids))==len(ids) and not (set(ids)&seen)
                assert not row['panel'] and all(t in (-1,0,1) for t in row['slot'])
                seen.update(ids)
                wanted=[r for j,r in enumerate(ids) if ph!='practice' or row['slot'][j]==1 or
                        (row['slot'][j]==0 and row['planned'][j]<0)]
                group=dict(row,index={r:j for j,r in enumerate(ids)},wanted=wanted,paths=defaultdict(dict))
                counts[ph+'_open']+=len(ids)
            elif e=='arrive':
                assert row['ph']==group['ph'] and row['ids']==group['wanted'] and not group['paths']
                group['arrival']=row
                group['reached']={r:j for j,r in enumerate(row['ids'])}
                counts[row['ph']+'_reached']+=len(row['ids'])
                counts[row['ph']+'_eligible']+=sum(c>=0 for c in row['cohort'])
            elif e in ('practice_seal','seal'):
                assert row['ph']==group['ph'] and not group['paths']
                group['book']=row
                if e=='practice_seal':
                    assert row['ph']=='practice'
                    group['select'],group['bought']=purchases(row,group)
                else:
                    assert row['ph']!='practice'
                    group['select']=evaluated(row,group)
            elif e=='path':
                ph,r=row['ph'],row['r']
                assert ph==group['ph'] and 'book' in group
                j,q=group['index'][r],group['reached'][r]
                items=group['paths'][r]
                z=check_path(row,group['op'][j],group['arrival']['obs'][q],items)
                assert z not in items and (z is None)==(not items)
                items[z]=row
                stats['cost/'+ph].update(episodes=1,steps=len(row['tr']))
            elif e=='fit':
                assert group['ph']=='practice'
                labels=close()
                assert row['effects']==labels and row['bill']==paid
                assert counts['practice_open']==row['count'] and all(math.isfinite(z) for z in row['loss'].values())
                fits.append(dict(count=row['count'],bill=row['bill'],effects=labels,loss=row['loss'],
                                 plans=dict(stats['practice/plans'])))
            elif e=='keep':
                close()
                assert row['values']==valid
                kept=max(KEEP,key=valid.get)
                assert row['keep']==kept
            elif e=='end':
                close()
                end=row
            else:
                raise ValueError(e)
    q=stats['practice/plans']
    assert end['keep']==kept and end['bill']==paid
    assert paid['R']['comparisons']==paid['U']['comparisons']==q['groups']
    assert paid['R']['episodes']==paid['U']['episodes']==counts['practice_reached']+2*q['groups']
    assert stats['cost/practice']['episodes']==paid['R']['episodes']+q['different']
    assert end['cost']==sum((Counter(v) for k,v in stats.items() if k.startswith('cost/')),Counter())
    assert counts['practice_open']==LAST==len(fits)*C['block']
    for ph,(_,k) in C['banks'].items():
        if not ph.startswith('practice'):
            assert counts[ph+'_open']==counts[ph+'_reached']==k*len(C['zones'])
    return dict(i=i,world=origin['world'],keep=kept,valid=valid,bill=paid,cost=end['cost'],counts=counts,
                fits=fits,stats=stats,examples=ex)

def combine(acc,t,name,fields):
    return [sum(acc[s+'/'+name][k] for s in t) for k in fields]

def tables(acc):
    fields=('n','sent','rescue','harm','net','vsS','both','timely','intact','physical','new','new_rescue','new_harm')
    with (E/'comparison.csv').open('x',encoding='utf-8-sig',newline='') as f:
        out=csv.writer(f)
        out.writerow(['tier','arm',*fields])
        for label in ('near','tight','combined'):
            t=('near','tight') if label=='combined' else (label,)
            base=sum(acc[s+'/S']['net'] for s in t)
            for arm in ARMS:
                v=combine(acc,t,arm,fields)
                m=dict(zip(fields,v))
                assert m['net']==m['rescue']-m['harm'] and m['vsS']==m['net']-base
                out.writerow([label,arm,*v])
    keys=('n','available','covered','offered_harm','sent','used','harm_used','missed_proposal','missed_use','net')
    diff=('changed','actual_path_changed','better','worse','gained_repair','lost_repair','harm_to_repair','repair_to_harm')
    with (E/'proposals.csv').open('x',encoding='utf-8-sig',newline='') as f:
        out=csv.writer(f)
        out.writerow(['tier','arm',*keys,*diff])
        for label in ('near','tight','combined'):
            t=('near','tight') if label=='combined' else (label,)
            for arm in (*BASE,*PAID,*PLUS):
                p=combine(acc,t,'proposal/'+arm,keys)
                d=combine(acc,t,'revision/'+arm,diff)
                m=dict(zip(keys,p))
                assert m['available']==m['covered']+m['missed_proposal']
                assert m['covered']==m['used']+m['missed_use'] and m['net']==m['used']-m['harm_used']
                out.writerow([label,arm,*p,*d])

def main():
    n=read(R/'exit.json')
    assert n['complete'] and n['done']==C['sources']
    for rel,h in read(R/'start.json')['pins'].items():
        assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==h
    with ProcessPoolExecutor(max_workers=C['workers']) as pool:
        rows=list(pool.map(verify,C['sources']))
    assert n['cost']==sum((Counter(r['cost']) for r in rows),Counter())
    acc=defaultdict(Counter)
    for r in rows:
        for k,v in r['stats'].items():
            acc[k].update(v)
    tables(acc)
    with (E/'results.json').open('x',encoding='utf-8') as f:
        json.dump(dict(native=n,sources=rows,pooled=acc),f,indent=2,ensure_ascii=False,allow_nan=False)
    print('verified',n['cost'],dict(sum((Counter(r['counts']) for r in rows),Counter())))

if __name__=='__main__':
    main()
