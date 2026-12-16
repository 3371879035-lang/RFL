"""Verify the closed loop from raw prospective choices and purchased practice."""
import csv
import gzip
import hashlib
import json
import math
import struct
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

E = Path(__file__).resolve().parent
ROOT = E.parents[2]
R = E/'run1'
sys.path.insert(0,str(E.parent/'paired_revision_learning_v351'))
from analyze351 import check_path, effect, physical, play, read

C = read(E/'contract.json')
LAST = C['stages'][-1]
NATURAL = ('Z','X','A3','U3')
MATCHED = ('UM','ZM','RM')
KEEP = ('S','K','P','X','A3','U3','Z','F'+str(LAST),'U'+str(LAST))
HEADS = tuple(a+str(t) for t in C['stages'] for a in 'FU')
ARMS = ('B','S','K','P',*NATURAL,*HEADS,*MATCHED,'retained')
COHORTS = ('defer','wait')

def f32(x):
    return struct.unpack('f',struct.pack('f',x))[0]

def probs(v):
    assert len(v)==3 and all(math.isfinite(x) and x>=0. for x in v) and abs(sum(v)-1.)<2e-6
    return v

def value(v):
    return f32(v[2]-v[0])

def need(v):
    a,b=v[0],v[2]
    den=max(f32(a+b),1e-12)
    return -f32(sum(f32(p*f32(math.log(max(f32(p/den),1e-12)))) for p in (a,b)))

def preferred(v,legal,ref):
    k=max(legal,key=v.__getitem__)
    return ref if v[ref]==v[k] else k

def indexed(row,group):
    a=group['arrival']
    js=[j for j,c in enumerate(a['cohort']) if c>=0]
    r=[a['ids'][j] for j in js]
    assert r==row['ids'] and len(row['proposal'])==len(r)
    return js,{k:j for j,k in enumerate(r)}

def practice_plan(row,group):
    a=group['arrival']
    ix,sel=indexed(row,group)
    keys,already,frozen=[],[],[]
    assert all(len(row[k])==len(ix) for k in ('safe','prior','current'))
    for q,j in enumerate(ix):
        m=a['nominal'][j]
        allowed=[u for u in range(4) if u!=m]
        k=row['proposal'][q]
        safe=row['safe'][q]
        assert len(safe)==4 and all(0.<=v<=1. for v in safe)
        assert k==preferred(safe,allowed,a['fixed'][j])
        current,initial=probs(row['current'][q]),probs(row['prior'][q])
        assert initial[2]==safe[k]
        keys.append((a['cohort'][j],group['goal'][group['index'][a['ids'][j]]]))
        already.append((value(current)>0.,need(current)))
        frozen.append((value(initial)>0.,need(initial)))
    part=[]
    buy=defaultdict(list)
    for plan in row['plan']:
        a0,a1=plan['F'],plan['U']
        z=plan['sites']
        assert len(z) in (1,2) and len({keys[k] for k in z})==1
        part.extend(z)
        assert plan['favorite'] in z and plan['frozen'] in z and a1 in z
        for key,ref in (('favorite',already),('frozen',frozen)):
            ref_index=max(z,key=ref.__getitem__)
            # Float32 log implementations can differ by an ulp in exact numerical ties.
            assert plan[key]==ref_index or (ref[plan[key]][0]==ref[ref_index][0] and
                abs(ref[plan[key]][1]-ref[ref_index][1])<2e-7)
        assert a0==(a1 if plan['diffuse'] else plan['favorite'])
        assert plan['moveF']==row['proposal'][a0] and plan['moveU']==row['proposal'][a1]
        assert plan['w']==(1. if len(z)==1 else 2/3 if a0==plan['favorite'] else 2.)
        buy[row['ids'][a0]].append('F')
        buy[row['ids'][a1]].append('U')
    assert sorted(part)==list(range(len(ix)))
    return sel,buy

def frozen_offers(row,group):
    a=group['arrival']
    js,sel=indexed(row,group)
    blind=row['ph'].startswith('blind')
    heads=HEADS if blind else ('F'+str(LAST),'U'+str(LAST))
    assert set(row['p'])==set(NATURAL+heads)
    assert set(row['chosen'])==set(NATURAL+heads+(MATCHED if blind else ()))==set(row['offers'])
    assert all(len(v)==len(js) for v in (*row['p'].values(),*row['chosen'].values(),*row['offers'].values(),
                                        row['Agrid'],row['Ugrid']))
    ratings={s:[value(probs(v)) for v in x] for s,x in row['p'].items()}
    for q,j in enumerate(js):
        n,ref=a['nominal'][j],a['fixed'][j]
        legal=[k for k in range(4) if k!=n]
        A,U=row['Agrid'][q],row['Ugrid'][q]
        assert len(A)==len(U)==4
        for w in (*A,*U):
            probs(w)
        b=preferred([v[2] for v in A],legal,ref)
        assert row['proposal'][q]==b and row['p']['Z'][q]==A[b]
        for arm,grid in (('A3',A),('U3',U)):
            pick=preferred([value(v) for v in grid],legal,ref)
            assert row['offers'][arm][q]==pick and row['p'][arm][q]==grid[pick]
        assert row['offers']['X'][q]==ref
        for arm,vs in ratings.items():
            assert row['chosen'][arm][q]==(vs[q]>0.)
        assert all(row['offers'][s][q]==b for s in ('Z',*heads,*(MATCHED if blind else ())))
    if blind:
        perm=row['perm']
        assert sorted(perm)==list(range(len(js)))
        for c in (0,1):
            items=[q for q in perm if a['cohort'][js[q]]==c]
            n=sum(row['chosen']['F'+str(LAST)][q] for q in items)
            desired=dict(RM=items[:n],
                         UM=sorted(items,key=ratings['U'+str(LAST)].__getitem__,reverse=True)[:n],
                         ZM=sorted(items,key=ratings['Z'].__getitem__,reverse=True)[:n])
            for arm,v in desired.items():
                assert set(v)=={q for q in items if row['chosen'][arm][q]}
    else:
        assert row['perm'] is None
    return sel

def verify(i):
    stats=defaultdict(Counter)
    counts,valid=Counter(),Counter()
    trained={a:Counter() for a in 'FU'}
    seen=set()
    examples={}
    fits=[]
    origin=group=kept=end=None

    def close():
        nonlocal group
        if group is None:
            return
        a,paths,ph=(group[k] for k in ('arrival','paths','ph'))
        assert set(paths)==set(a['ids'])
        labels={s:[0,0,0] for s in 'FU'}
        for j,r in enumerate(a['ids']):
            k=group['index'][r]
            goal,t=group['goal'][k],group['slot'][k]
            n,co=a['nominal'][j],a['cohort'][j]
            assert goal in (1,2) and n==a['obs'][j][1]
            assert co==(0 if t==0 and group['planned'][k]<0 else 1 if t==1 and a['planned'][j]<0 else -1)
            f=paths[r]
            base=f[None]
            ix=group['select'].get(r)
            assert (ix is not None)==(co>=0)
            book=group['book']
            b=(1,book['proposal'][ix]) if ix is not None else None
            if ph=='practice':
                pay=group['purchases'].get(r,[])
                assert set(f)==({None,b} if pay else {None})
                for arm in 'FU':
                    trained[arm].update(episodes=1,steps=len(base['tr']))
                    if arm in pay:
                        y=f[b]
                        u=effect(base['z'],y['z'],goal)
                        labels[arm][u+1]+=1
                        trained[arm].update(episodes=1,steps=len(y['tr']),paired=1)
                        pf,pz=book['current'][ix],book['prior'][ix]
                        stats['practice/'+arm].update(n=1,rescue=int(u==1),harm=int(u==-1),net=u,
                            would_use=int(value(pf)>0.),prior_would_use=int(value(pz)>0.),
                            expected_rescue=pf[2],expected_harm=pf[0],
                            actual_use_bad=int(value(pf)>0. and u==-1),actual_use_no_gain=int(value(pf)>0. and u<=0))
                continue
            S=play(t,group['planned'][k] if t==0 else a['planned'][j]) if t>=0 else None
            P=play(t,group['primary'][k] if t==0 else a['choice_P'][j]) if t>=0 else None
            older=group['older']
            K=None if origin['kept349']=='B' else (play(0,older[k]) if older is not None else P)
            assert not(ix is not None and S is not None)
            take={arm:(1,book['offers'][arm][ix]) if ix is not None and z[ix] else S for arm,z in book['chosen'].items()}
            take.update(B=None,S=S,K=K,P=P)
            wants=set(take.values())
            extra=ph.startswith('blind') and ix is not None and b not in wants
            if extra:
                wants.add(b)
            assert set(f)==wants
            outcome={arm:effect(base['z'],f[key]['z'],goal) for arm,key in take.items()}
            if ph.startswith('validation'):
                for arm in KEEP:
                    valid[arm]+=outcome[arm]
                continue
            tier=ph.split('_')[-1]
            take['retained']=take[kept]
            outcome['retained']=outcome[kept]
            for arm,key in take.items():
                z,u=f[key],outcome[arm]
                stats[tier+'/'+arm].update(n=1,sent=int(key is not None),physical=int(physical(base,z)),
                    rescue=int(u==1),harm=int(u==-1),net=u,vsS=u-outcome['S'],both=int(z['z']==3),
                    timely=int(bool(z['z']&1)),intact=int(bool(z['z']&2)),
                    new=int(ix is not None and key is not None),
                    new_rescue=int(ix is not None and u==1),new_harm=int(ix is not None and u==-1))
            if ix is not None:
                real=f[b]
                u=effect(base['z'],real['z'],goal)
                stats[tier+'/proposal'].update(n=1,rescue=int(u==1),harm=int(u==-1),neutral=int(u==0),
                    alias=int(not physical(base,real)),extra=int(extra),extra_steps=len(real['tr']) if extra else 0)
                stats[tier+'/proposal/'+COHORTS[co]].update(n=1,rescue=int(u==1),harm=int(u==-1),neutral=int(u==0))
                z=book['chosen']['Z'][ix]
                for ar in ('Z',*HEADS,*MATCHED):
                    chosen=book['chosen'][ar][ix]
                    stats[tier+'/use/'+ar].update(n=1,take=int(chosen),good=int(chosen and u==1),
                        harm=int(chosen and u==-1),unused_good=int(not chosen and u==1),net=u if chosen else 0)
                    if ar not in MATCHED:
                        est=book['p'][ar][ix]
                        stats[tier+'/belief/'+ar].update(n=1,take=int(chosen),
                            expected_rescue=est[2] if chosen else 0.,expected_harm=est[0] if chosen else 0.,
                            brier=sum((q-int(m==u+1))**2 for m,q in enumerate(est)),
                            nll=-math.log(max(est[u+1],1e-30)))
                    if ar!='Z':
                        update='none'
                        if z!=chosen and u!=0:
                            update=('good_added' if u==1 else 'bad_added') if chosen else ('good_lost' if u==1 else 'bad_avoided')
                        stats[tier+'/revision/'+ar].update(n=1,changed=int(z!=chosen),
                            changed_neutral=int(z!=chosen and u==0),good_added=int(update=='good_added'),
                            bad_added=int(update=='bad_added'),good_lost=int(update=='good_lost'),
                            bad_avoided=int(update=='bad_avoided'),net=(int(chosen)-int(z))*u)
                        if ar=='F'+str(LAST) and update not in ('none',) and update not in examples:
                            examples[update]=dict(r=r,tier=tier,kind=COHORTS[co],g=goal,
                                proposal=b,executed=real['tr'][1][2],base=base['z'],proposed=real['z'],u=u,
                                Z=book['p']['Z'][ix],F=book['p'][ar][ix])
            final='F'+str(LAST)
            pairs=[(final,s) for s in ('S','Z','X','A3','U3','U'+str(LAST),*MATCHED)]
            pairs += [('U'+str(LAST),s) for s in ('S','Z','X','U3')]+[('retained','S'),('retained','K')]
            for ar,ref in pairs:
                d=outcome[ar]-outcome[ref]
                stats[tier+'/pair/'+ar+'-'+ref].update(n=1,better=int(d>0),worse=int(d<0),net=d,
                    different=int(take[ar]!=take[ref]),both=int(f[take[ar]]['z']==3)-int(f[take[ref]]['z']==3))
        if ph=='practice':
            r=group['book']
            for plan in r['plan']:
                c=len(plan['sites'])==2
                v=plan['frozen']!=plan['favorite']
                stats['practice/groups'].update(groups=1,paired_groups=int(c),singletons=int(not c),
                    different_trials=int(plan['F']!=plan['U']),favorite_changed=int(v),
                    actual_focus_changed=int(v and not plan['diffuse']),shared=int(plan['F']==plan['U']))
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
                ph,ids=row['ph'],row['ids']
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
                    assert group['ph']=='practice'
                    group['select'],group['purchases']=practice_plan(row,group)
                else:
                    assert group['ph']!='practice'
                    group['select']=frozen_offers(row,group)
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
                assert row['effects']==labels and row['bill']==trained
                assert counts['practice_open']==row['count'] and all(math.isfinite(z) for z in row['loss'].values())
                q=stats['practice/groups']
                fits.append(dict(count=row['count'],bill=row['bill'],effects=labels,loss=row['loss'],
                    experiments=dict(q)))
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
    n=stats['practice/groups']
    assert end['keep']==kept and end['bill']==trained
    assert trained['F']['episodes']==trained['U']['episodes']==counts['practice_reached']+n['groups']
    assert n['groups']==trained['F']['paired']==trained['U']['paired']
    assert counts['practice_eligible']==2*n['paired_groups']+n['singletons']
    assert stats['cost/practice']['episodes']==trained['F']['episodes']+n['different_trials']
    assert end['cost']==sum((Counter(v) for k,v in stats.items() if k.startswith('cost/')),Counter())
    assert counts['practice_open']==LAST==len(fits)*C['block']
    for ph,(_,k) in C['banks'].items():
        if not ph.startswith('practice'):
            assert counts[ph+'_open']==counts[ph+'_reached']==k*len(C['zones'])
    return dict(i=i,world=origin['world'],keep=kept,valid=valid,bill=trained,cost=end['cost'],counts=counts,
                fits=fits,stats=stats,examples=examples)

def combine(acc,tiers,name,fields):
    return [sum(acc[t+'/'+name][q] for t in tiers) for q in fields]

def tables(acc):
    fields=('n','sent','physical','rescue','harm','net','vsS','both','timely','intact','new','new_rescue','new_harm')
    with (E/'comparison.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['tier','arm',*fields])
        for label in ('near','tight','combined'):
            scope=('near','tight') if label=='combined' else (label,)
            base=sum(acc[t+'/S']['net'] for t in scope)
            for ar in ARMS:
                a=combine(acc,scope,ar,fields)
                m=dict(zip(fields,a))
                assert m['net']==m['rescue']-m['harm'] and m['vsS']==m['net']-base
                w.writerow([label,ar,*a])
    fields=('n','changed','changed_neutral','good_added','bad_avoided','good_lost','bad_added','net')
    with (E/'revisions.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['tier','arm',*fields])
        for label in ('near','tight','combined'):
            scope=('near','tight') if label=='combined' else (label,)
            for ar in (*HEADS,*MATCHED):
                a=combine(acc,scope,'revision/'+ar,fields)
                m=dict(zip(fields,a))
                assert m['net']==m['good_added']+m['bad_avoided']-m['good_lost']-m['bad_added']
                assert m['changed']==m['changed_neutral']+sum(m[x] for x in fields[3:7])
                w.writerow([label,ar,*a])

def main():
    n=read(R/'exit.json')
    assert n['complete'] and n['done']==C['sources']
    for rel,h in read(R/'start.json')['pins'].items():
        assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==h
    with ProcessPoolExecutor(max_workers=C['workers']) as p:
        rows=list(p.map(verify,C['sources']))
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
