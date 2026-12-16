"""Rebuild V353 coverage, use, harm and charges from the saved native traces."""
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
METHODS = ('F','A2','A3','U3')
KEEP = ('S','K','P','X','O',*(a+str(LAST) for a in METHODS))
COHORTS = ('defer','wait')
NAMES = ('B','S','K','P','X','O',*(a+str(t) for t in C['stages'] for a in METHODS),'retained')

def real32(x):
    return struct.unpack('f',struct.pack('f',x))[0]

def best(vals,legal,ref):
    a = max(legal,key=lambda i: vals[i])
    return ref if ref in legal and vals[ref]==vals[a] else a

def probs(p):
    assert len(p)==3 and min(p)>=0. and all(math.isfinite(x) for x in p) and abs(sum(p)-1.)<2e-6
    return p

def offers(row,arrival,held):
    where = [j for j,c in enumerate(arrival['cohort']) if c>=0]
    ids = [arrival['ids'][j] for j in where]
    ts = C['stages'] if held else [LAST]
    out,choose,grid,prior = (row[k] for k in ('offers','choose','grid','old'))
    assert ids==row['ids']
    assert set(prior)=={'X','O'} and set(grid)=={a+str(t) for t in ts for a in 'AU'}
    assert set(choose)=={'X','O',*(a+str(t) for t in ts for a in METHODS)}
    assert set(out)==set(choose)|{'Aplus'}
    assert all(len(v)==len(ids) for v in (*out.values(),*choose.values(),*grid.values(),*prior.values()))
    for k,j in enumerate(where):
        n,b,c = (arrival[a][j] for a in ('nominal','primary','fixed'))
        legal = [a for a in range(4) if a!=n]
        assert c in legal and b in legal and c!=b
        for a in ('X','O'):
            t = probs(prior[a][k])
            assert out[a][k]==c and choose[a][k]==(t[2]>t[0])
        for t in ts:
            t = str(t)
            A,U = grid['A'+t][k],grid['U'+t][k]
            assert len(A)==len(U)==4
            vl,vr = [[real32(probs(p)[2]-p[0]) for p in q] for q in (A,U)]
            want = dict(F=c,A2=best(vl,[i for i in legal if i!=b],c),
                        A3=best(vl,legal,c),U3=best(vr,legal,c))
            for a,w in want.items():
                assert out[a+t][k]==w and choose[a+t][k]==((vr if a=='U3' else vl)[w]>0.)
            if int(t)==LAST:
                assert out['Aplus'][k]==best([x[2] for x in A],legal,c)
    return {r:j for j,r in enumerate(ids)}

def trials(row,arrival):
    where = [j for j,c in enumerate(arrival['cohort']) if c>=0]
    ids = [arrival['ids'][j] for j in where]
    assert row['ids']==ids and len(row['plans'])==len(row['directions'])==len(ids)
    for j,x,vals in zip(where,row['plans'],row['directions']):
        k = arrival['nominal'][j]
        assert sorted(x['order'])==[a for a in range(4) if a!=k]
        assert len(vals)==4 and all(math.isfinite(v) and v>=0. for v in vals)
        assert x['fav']==max(x['order'],key=lambda a:vals[a])
        assert x['uniform'] in x['order'] and x['U']==x['uniform']
        assert x['A']==(x['U'] if x['diffuse'] else x['fav'])
        assert x['w']==(.5 if x['A']==x['fav'] else 2.)
    return dict(zip(ids,row['plans']))

def verify(i):
    seen = set()
    stats = defaultdict(Counter)
    examples = {}
    counts,valid = Counter(),Counter()
    trained = {a:Counter() for a in 'AU'}
    fits = []
    origin = group = kept = end = None

    def close():
        nonlocal group
        if group is None:
            return
        a = group['arrival']
        ph = group['ph']
        paths = group['paths']
        assert set(paths)==set(a['ids'])
        labels = {s:[0,0,0] for s in 'AU'}
        for j,r in enumerate(a['ids']):
            k = group['index'][r]
            f = paths[r]
            b = f[None]
            g,s = group['goal'][k],group['slot'][k]
            n,p,c,o = (a[key][j] for key in ('nominal','primary','fixed','cohort'))
            assert g in (1,2)
            assert o==(0 if s==0 and group['planned'][k]<0 else 1 if s==1 and a['planned'][j]<0 else -1)
            assert n==a['obs'][j][1] and len({n,p,c})==3
            nominee = [x for x in range(4) if x!=n]
            if ph=='practice':
                assert (r in group['trials'])==(o>=0)
                order = group['trials'].get(r)
                keys = {None} | ({(1,order[s]) for s in 'AU'} if order is not None else set())
                assert set(f)==keys
                for arm in 'AU':
                    trained[arm].update(episodes=1,steps=len(b['tr']))
                    if order is not None:
                        y = f[1,order[arm]]
                        u = effect(b['z'],y['z'],g)
                        labels[arm][u+1] += 1
                        trained[arm].update(episodes=1,steps=len(y['tr']),paired=1)
                        stats['practice/'+arm].update(n=1,rescue=int(u==1),harm=int(u==-1),net=u)
                if order is not None:
                    stats['practice/pair'].update(n=1,shared=int(order['A']==order['U']),
                        targeted=int(not order['diffuse']),favored=int(order['A']==order['fav']),
                        actual_two=int(len(f)==3))
                continue
            ix = group['index_seal'].get(r)
            assert (ix is not None)==(o>=0)
            S = play(s,group['planned'][k] if s==0 else a['planned'][j]) if s>=0 else None
            P = play(s,group['primary'][k] if s==0 else a['choice_P'][j]) if s>=0 else None
            h = group['older']
            K = None if origin['kept349']=='B' else (play(0,h[k]) if h is not None else P)
            book = group['seal']
            if ix is not None:
                assert S is None
            put = {key:(1,book['offers'][key][ix]) if ix is not None and v[ix] else S for key,v in book['choose'].items()}
            put.update(B=None,S=S,P=P,K=K)
            wants = set(put.values())
            panel = ix is not None and r in group['audit']
            obs = {(1,v) for v in nominee} if panel else set()
            assert wants | obs==set(f)
            u = {key:effect(b['z'],f[z]['z'],g) for key,z in put.items()}
            if ph.startswith('validation'):
                for arm in KEEP:
                    valid[arm] += u[arm]
                continue
            tier = ph.split('_')[-1]
            if r in group['audit']:
                stats[tier+'/panel_scope'].update(roots=1,eligible=int(panel),
                    deferred=int(o==0),waited=int(o==1),pass_at_open=int(s<0),already_advised=int(S is not None))
            put['retained'] = put[kept]
            u['retained'] = u[kept]
            for arm,x in put.items():
                z = f[x]
                stats[tier+'/'+arm].update(n=1,sent=int(x is not None),physical=int(physical(b,z)),
                    rescue=int(u[arm]==1),harm=int(u[arm]==-1),net=u[arm],vsS=u[arm]-u['S'],both=int(z['z']==3),
                    timely=int(bool(z['z']&1)),intact=int(bool(z['z']&2)),
                    new=int(ix is not None and x is not None),
                    new_rescue=int(ix is not None and u[arm]==1),new_harm=int(ix is not None and u[arm]==-1))
            if ix is not None:
                stats[tier+'/reopened'].update(n=1,defer=int(o==0),wait=int(o==1))
                for arm,v in book['choose'].items():
                    if v[ix]:
                        p0 = book['old'][arm][ix] if arm in ('X','O') else book['grid'][('U'+arm[2:] if arm.startswith('U3') else
                            'A'+arm[(1 if arm.startswith('F') else 2):])][ix][book['offers'][arm][ix]]
                        stats[tier+'/chosen/'+arm].update(n=1,expected_rescue=p0[2],expected_harm=p0[0],
                                                          actual_rescue=int(u[arm]==1),actual_harm=int(u[arm]==-1))
            if panel:
                d = {z:effect(b['z'],f[1,z]['z'],g) for z in nominee}
                live = [v for v in nominee if d[v]==1]
                bo = ['all',COHORTS[o]]
                for label in bo:
                    m = tier+'/coverage/'+label+'/'
                    stats[m+'capacity'].update(n=1,possible=int(bool(live)),two_menu=int(any(v!=p for v in live)),
                        only_primary=int(live==[p]),fixed_possible=int(d[c]==1),none_safe=int(not live),
                        n1=int(len(live)==1),n2=int(len(live)==2),n3=int(len(live)==3),
                        any_harm=int(any(v<0 for v in d.values())),all_harm=int(all(v<0 for v in d.values())),
                        requests=3,actual_alias_B=sum(not physical(b,f[1,z]) for z in nominee),
                        additional=len(obs-wants),additional_steps=sum(len(f[z]['tr']) for z in obs-wants))
                    for arm,moves in book['offers'].items():
                        at = moves[ix]
                        hit = d[at]==1
                        take = arm in book['choose'] and book['choose'][arm][ix]
                        assert arm=='Aplus' or (take==(put[arm]==(1,at)))
                        stats[m+arm].update(n=1,covered=int(hit),available_unproposed=int(bool(live) and not hit),
                            offered_harm=int(d[at]<0),adopted=int(take),good_used=int(hit and take),
                            good_not_used=int(hit and not take),harm_used=int(take and d[at]<0),net=d[at] if take else 0,
                            different_nominee=int(at!=c),alias=int(not physical(b,f[1,at])))
                seq = {tuple(x[2] for x in b['tr']): b}
                for z in nominee:
                    y=f[1,z]
                    key=tuple(x[2] for x in y['tr'])
                    if key in seq:
                        assert not physical(seq[key],y)
                    else:
                        seq[key]=y
                stats[tier+'/panel_tracks'].update(n=1,distinct_actions=len(seq))
                ac = book['offers']['A3'+str(LAST)][ix]
                use = book['choose']['A3'+str(LAST)][ix]
                for tag,test in [
                    ('old_missed',bool(live) and d[c]!=1),
                    ('only_primary',live==[p]),
                    ('new_found',d[ac]==1 and d[c]!=1),
                    ('new_skipped',d[ac]==1 and not use),
                    ('new_harm',d[ac]<0 and use)]:
                    if test and tag not in examples:
                        examples[tag]=dict(r=r,cohort=COHORTS[o],tier=tier,g=g,nominal=n,primary=p,old=c,
                            new=ac,use=use,base=b['z'],actions={l:dict(z=f[1,l]['z'],effect=d[l],
                            executed=f[1,l]['tr'][1][2]) for l in nominee})
            pairs = [('A3'+str(LAST),q) for q in ('S','K','X','O','F'+str(LAST),'A2'+str(LAST),'U3'+str(LAST))]
            pairs += [('F'+str(LAST),'X'),('U3'+str(LAST),'S'),('retained','S'),('retained','K')]
            for a0,a1 in pairs:
                d=u[a0]-u[a1]
                stats[tier+'/pair/'+a0+'-'+a1].update(n=1,better=int(d>0),worse=int(d<0),net=d,
                    different=int(put[a0]!=put[a1]),both=int(f[put[a0]]['z']==3)-int(f[put[a1]]['z']==3))
        group = None
        return labels

    with gzip.open(R/f'{i}.jsonl.gz','rt',encoding='utf-8') as f:
        for line in f:
            x = json.loads(line)
            e = x['ev']
            if e=='origin':
                assert origin is None
                origin=x
            elif e=='open':
                close()
                ph,ids=x['ph'],x['ids']
                assert not ph.startswith('held') or kept is not None
                assert len(set(ids))==len(ids) and not (set(ids)&seen)
                seen.update(ids)
                expect = ids[::C['panel_stride']] if ph.startswith('held') else []
                assert x['panel']==expect and all(t in (-1,0,1) for t in x['slot'])
                wanted=[r for j,r in enumerate(ids) if ph!='practice' or x['slot'][j]==1 or
                        (x['slot'][j]==0 and x['planned'][j]<0)]
                group=dict(x,index={r:j for j,r in enumerate(ids)},paths=defaultdict(dict),wanted=wanted,audit=set(expect))
                counts[ph+'_open']+=len(ids)
                counts[ph+'_panel']+=len(expect)
            elif e=='arrive':
                assert x['ph']==group['ph'] and x['ids']==group['wanted'] and not group['paths']
                group['arrival']=x
                group['reached']={r:j for j,r in enumerate(x['ids'])}
                counts[x['ph']+'_reached']+=len(x['ids'])
                counts[x['ph']+'_eligible']+=sum(c>=0 for c in x['cohort'])
            elif e=='trials':
                assert x['ph']==group['ph']=='practice' and not group['paths']
                group['trials']=trials(x,group['arrival'])
            elif e=='seal':
                assert x['ph']==group['ph']!='practice' and not group['paths']
                group['index_seal']=offers(x,group['arrival'],x['ph'].startswith('held'))
                group['seal']=x
            elif e=='path':
                ph,r=x['ph'],x['r']
                assert ph==group['ph'] and ('trials' if ph=='practice' else 'seal') in group
                q,j=group['index'][r],group['reached'][r]
                f0=group['paths'][r]
                z=check_path(x,group['op'][q],group['arrival']['obs'][j],f0)
                assert z not in f0 and (z is None)==(not f0)
                f0[z]=x
                stats['cost/'+ph].update(episodes=1,steps=len(x['tr']))
            elif e=='fit':
                assert group['ph']=='practice'
                labels=close()
                assert x['count']==counts['practice_open'] and x['effects']==labels
                assert all(x['bill'][s]==trained[s] for s in 'AU') and all(math.isfinite(v) for v in x['loss'].values())
                fits.append(dict(count=x['count'],effects=labels,bill=x['bill'],loss=x['loss']))
            elif e=='keep':
                close()
                assert x['values']==valid
                kept=max(KEEP,key=valid.get)
                assert x['keep']==kept
            elif e=='end':
                close()
                end=x
            else:
                raise ValueError(e)
    assert end['keep']==kept and end['bill']==trained
    assert trained['A']['episodes']==trained['U']['episodes']==counts['practice_reached']+counts['practice_eligible']
    assert trained['A']['paired']==trained['U']['paired']==counts['practice_eligible']
    assert stats['cost/practice']['episodes']==trained['A']['episodes']+stats['practice/pair']['actual_two']
    assert counts['practice_open']==LAST==len(fits)*C['block']
    for ph,(_,n) in C['banks'].items():
        if ph.startswith('practice'):
            continue
        assert counts[ph+'_open']==counts[ph+'_reached']==n*len(C['zones'])
    assert end['cost']==sum((Counter(x) for k,x in stats.items() if k.startswith('cost/')),Counter())
    return dict(i=i,world=origin['world'],keep=kept,valid=valid,cost=end['cost'],counts=counts,stats=stats,
                fits=fits,bill=trained,examples=examples)

def tables(acc):
    fields=('n','sent','physical','rescue','harm','net','vsS','both','timely','intact','new','new_rescue','new_harm')
    with (E/'comparison.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['tier','arm',*fields])
        for tier in ('near','tight','combined'):
            ks=('near','tight') if tier=='combined' else (tier,)
            for a in NAMES:
                v={d:sum(acc[q+'/'+a][d] for q in ks) for d in fields}
                assert v['net']==v['rescue']-v['harm']
                assert v['vsS']==v['net']-sum(acc[q+'/S']['net'] for q in ks)
                if a not in ('K','P','B','retained'):
                    assert v['vsS']==v['new_rescue']-v['new_harm']
                w.writerow([tier,a,*[v[k] for k in fields]])
    fields=('n','covered','available_unproposed','offered_harm','adopted','good_used','good_not_used','harm_used','net','different_nominee','alias')
    with (E/'coverage.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['tier','reopen_origin','arm','possible',*fields])
        for tier in ('near','tight','combined'):
            ks=('near','tight') if tier=='combined' else (tier,)
            for origin in ('all',*COHORTS):
                q=tier
                ns=[z+'/coverage/'+origin+'/' for z in ks]
                possible=sum(acc[z+'capacity']['possible'] for z in ns)
                for a in ('X','O',*(a+str(t) for t in C['stages'] for a in METHODS),'Aplus'):
                    v={d:sum(acc[z+a][d] for z in ns) for d in fields}
                    assert possible==v['covered']+v['available_unproposed']
                    assert v['covered']==v['good_used']+v['good_not_used'] and v['net']==v['good_used']-v['harm_used']
                    w.writerow([q,origin,a,possible,*[v[k] for k in fields]])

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
        json.dump(dict(native=n,sources=rows,pooled=acc),f,ensure_ascii=False,indent=2,allow_nan=False)
    print('verified',n['cost'],dict(sum((Counter(r['counts']) for r in rows),Counter())))

if __name__=='__main__':
    main()
