"""Read native tapes only: reconstruct commitments, paid comparisons, retentions and outcomes."""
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
sys.path.insert(0,str(E.parent/'revisable_proposal_v355'))
from analyze355 import check_path,effect,physical,play,positions,preferred,probs,read,value

C=read(E/'contract.json')
LAST=C['stages'][-1]
T='T'+str(LAST)
U='U'+str(LAST)
ST=tuple(m+str(t) for t in C['stages'] for m in 'TU')
A=('Z','G6','V6','I','C','M0',*ST,'W','I@T','C@T','U@T')
ARM=('B','S',*A,'retained')

def init_logit(p):
    p=min(1.-1e-6,max(1e-6,p))
    return math.log(p/(1.-p))

def check_book(row,bl):
    a=bl['arrival']
    js,loc=positions(row,bl)
    pr=bl['ph']=='practice'
    stages=[LAST] if bl['ph'].startswith('validation') else C['stages']
    expected={'T','U'} if pr else {m+str(t) for m in 'TU' for t in stages}
    assert set(row['delta'])==expected
    n=len(js)
    assert all(len(row[k])==n for k in ('safeI','safeC','I','C','reference'))
    assert all(len(d)==n for d in row['delta'].values())
    if pr:
        assert len(row['plan'])==len(row['start'])==n and set(row['current'])=={'T','U'}
    else:
        blind=bl['ph'].startswith('blind')
        keys={'Z','G6','V6','I','C','M0',*expected}
        if blind:
            keys.add('W')
        assert set(row['prob'])==keys
        assert set(row['offers'])==set(row['chosen'])==keys|({'I@T','C@T','U@T'} if blind else set())
        assert all(len(v)==n for v in (*row['offers'].values(),*row['chosen'].values(),*row['prob'].values()))
    for q,j in enumerate(js):
        nom=a['nominal'][j]
        menu=[m for m in range(4) if m!=nom]
        inc,chal=row['I'][q],row['C'][q]
        def prior(k):
            y=row['safe'+k][q]
            assert len(y)==4 and all(0<=z<=1 for z in y)
            assert row[k][q]==preferred(y,menu,row['reference'][q])
            return y
        p1,p2=prior('I'),prior('C')
        init=(row['start'] if pr else row['init'])[q]
        di=sum(init_logit(z[chal])-init_logit(z[inc]) for z in (p1,p2))*.5
        assert init in (inc,chal)
        # Predictions are float32. A clipped logit at p near 1 differs slightly
        # from Python's float64 clip. Compare strict order away from that rounding region.
        sat=any(z[k]>1.-1.1e-6 for z in (p1,p2) for k in (inc,chal))
        assert init==(chal if di>0 else inc) or abs(di)<(.02 if sat else 3e-5)
        for m,d in row['delta'].items():
            assert math.isfinite(d[q])
            assert (row['current'] if pr else row['offers'])[m][q]==(chal if d[q]>0 else inc)
        if pr:
            p=row['plan'][q]
            if p[0]=='pair':
                assert inc!=chal and p[1] in menu and p[1]!=inc
            elif p[0]=='check':
                assert 0<=p[1]<4 and p[2]==(inc,chal,row['current']['T'][q],row['current']['U'][q])[p[1]]
            else:
                assert p==['base'] and inc==chal
        else:
            of=row['offers']
            assert inc==of['I'][q]==of['Z'][q] and chal==of['C'][q]==of['G6'][q]==of['V6'][q]
            assert of['M0'][q]==init
            assert all(v[q] in (inc,chal) for v in of.values())
            assert all(row['chosen'][m][q]==(value(probs(v[q]))>0.) for m,v in row['prob'].items())
            for m in ('M0',T,U)+(('W',) if blind else ()):
                assert row['prob'][m][q]==row['prob']['I' if of[m][q]==inc else 'C'][q]
            if blind:
                for m,k in [('I@T','I'),('C@T','C'),('U@T',U)]:
                    assert of[m][q]==of[k][q] and row['chosen'][m][q]==row['chosen'][T][q]
    if not pr and blind:
        order=row['perm']
        assert sorted(order)==list(range(n))
        for co in (0,1):
            for goal in (1,2):
                site=[q for q in order if row['I'][q]!=row['C'][q] and a['cohort'][js[q]]==co
                      and bl['goal'][bl['index'][row['ids'][q]]]==goal]
                count=sum(row['offers'][T][q]!=row['I'][q] for q in site)
                assert site[:count]==[q for q in site if row['offers']['W'][q]!=row['I'][q]]
    return loc

def verify(i):
    measure=defaultdict(Counter)
    stats=defaultdict(Counter)
    cover=defaultdict(Counter)
    direction=defaultdict(Counter)
    random_cells=defaultdict(Counter)
    val=Counter()
    bill={m:Counter() for m in ('B','T','U','gate')}
    kinds=Counter()
    phases=defaultdict(Counter)
    examples={}
    tape=set()
    curve=[]
    total_direction=Counter()
    origin=bl=end=kept=None
    def close():
        nonlocal bl
        if bl is None:
            return
        arrival=bl['arrival']
        ph=bl['ph']
        row=bl['book']
        assert set(bl['paths'])==set(arrival['ids'])
        now=Counter()
        gate_labels=[0,0,0]
        for q,r in enumerate(arrival['ids']):
            k=bl['index'][r]
            j=bl['sel'].get(r)
            t=bl['slot'][k]
            g=bl['goal'][k]
            co=arrival['cohort'][q]
            nom=arrival['nominal'][q]
            assert g in (1,2) and nom==arrival['obs'][q][1]
            assert co==(0 if t==0 and bl['planned'][k]<0 else 1 if t==1 and arrival['planned'][q]<0 else -1)
            assert (j is not None)==(co>=0)
            paths=bl['paths'][r]
            base=paths[None]
            if ph=='practice':
                bill['B'].update(episodes=1,steps=len(base['tr']))
                want={None}
                if j is not None:
                    inc,chal=row['I'][j],row['C'][j]
                    p=row['plan'][j]
                    assert r==row['ids'][j]
                    kinds.update(eligible=1,dispute=int(inc!=chal))
                    if p[0]=='pair':
                        other=p[1]
                        want.update((1,b) for b in (inc,chal,other))
                        assert list(paths)[1]==(1,row['current']['T'][j])
                        kinds.update(pair=1,uniform_hit=int(other==chal))
                        l=paths[1,inc]
                        left=effect(base['z'],l['z'],g)==1
                        for m,z in [('T',chal),('U',other)]:
                            f=paths[1,z]
                            right=effect(base['z'],f['z'],g)==1
                            now[m]+=int(left!=right)
                            kinds[m+'_old_only']+=int(left and not right)
                            kinds[m+'_other_only']+=int(right and not left)
                            kinds[m+'_different_trajectory']+=int(physical(l,f))
                            bill[m].update(episodes=2,positions=1,steps=len(l['tr'])+len(f['tr']))
                    elif p[0]=='check':
                        _,owner,b=p
                        want.add((1,b))
                        f=paths[1,b]
                        gate_labels[effect(base['z'],f['z'],g)+1]+=1
                        bill['gate'].update(episodes=1,positions=1,steps=len(f['tr']))
                        kinds.update(check=1,check_disputed=int(inc!=chal))
                        kinds['check_'+str(owner)]+=1
                        if owner in (2,3):
                            m=('T','U')[owner-2]
                            kinds[m+'_directed_check']+=1
                            kinds[m+'_different_purchase_from_untrained']+=int(b!=row['start'][j])
                    else:
                        kinds.update(base_only_eligible=1)
                assert set(paths)==want
                continue
            S=None if t<0 else play(t,bl['planned'][k] if t==0 else arrival['planned'][q])
            assert j is None or S is None
            picks={m:(1,row['offers'][m][j]) if j is not None and take[j] else S for m,take in row['chosen'].items()}
            picks.update(S=S,B=None)
            full={(1,b) for b in range(4) if b!=nom} if ph.startswith('blind') and j is not None else set()
            used=set(picks.values())
            assert set(paths)==used|full
            u0=lambda z:effect(base['z'],paths[z]['z'],g)
            if ph.startswith('validation'):
                for m in (T,'I'):
                    val[m]+=u0(picks[m])
                continue
            tier=ph.split('_')[-1]
            picks['retained']=picks[kept]
            for m,key in picks.items():
                obj=paths[key]['z']
                y=u0(key)
                stats[tier+'/'+m].update(n=1,sent=int(key is not None),physical=int(physical(base,paths[key])),
                    both=int(obj==3),timely=int(bool(obj&1)),intact=int(bool(obj&2)),vsS=y-u0(S),
                    new=int(j is not None and key is not None),new_rescue=int(j is not None and y==1),
                    new_harm=int(j is not None and y==-1))
            if j is None:
                continue
            inc,chal=row['I'][j],row['C'][j]
            li,lc=u0((1,inc)),u0((1,chal))
            ri,rc=li==1,lc==1
            possible=any(u0(key)==1 for key in full)
            sup=measure[tier]
            sup.update(n=1,any=int(possible),both=int(ri and rc),old_only=int(ri and not rc),
                new_only=int(rc and not ri),neither=int(not ri and not rc),other_only=int(possible and not (ri or rc)),
                dispute=int(inc!=chal),different_path=int(physical(paths[1,inc],paths[1,chal])),
                extra=len(full-used),extra_steps=sum(len(paths[z]['tr']) for z in full-used))
            group=random_cells[(tier,co,g)]
            if inc!=chal:
                group.update(n=1,n_switch=int(row['offers'][T][j]==chal),ei=int(ri),ec=int(rc),
                             old_only=int(ri and not rc),new_only=int(rc and not ri))
            for m,of in row['offers'].items():
                b=of[j]
                key=(1,b)
                valb=u0(key)
                pick_c=b!=inc
                stack=cover[tier+'/'+m]
                start_ok=u0((1,row['init'][j]))==1
                alt_ok=u0((1,row['offers'][U][j]))==1
                used_here=picks[m] is not None
                stack.update(n=1,changed=int(pick_c),covered=int(valb==1),harm_if_sent=int(valb==-1),
                    gained=int(not ri and valb==1),lost=int(ri and valb!=1),old_saved=int(ri and not rc and b==inc),
                    new_missed=int(not ri and rc and b==inc),missed_by_offer=int(possible and valb!=1),
                    missed_by_use=int(valb==1 and not used_here),
                    novel_sent=int(not ri and rc and pick_c and used_here),
                    incumbent_only_sent=int(ri and not rc and not pick_c and used_here),
                    fixed_initial=int(not start_ok and valb==1),broke_initial=int(start_ok and valb!=1),
                    fixed_uniform=int(not alt_ok and valb==1),broke_uniform=int(alt_ok and valb!=1),
                    rel_net=valb-li,added_harm=int(li!=-1 and valb==-1),removed_harm=int(li==-1 and valb!=-1),
                    true_bid=int(physical(paths[key],paths[1,inc])),changed_from_start=int(b!=row['init'][j]))
            if ri!=rc:
                for arm,ds in row['delta'].items():
                    d=ds[j]
                    # P(C is the sole repair | exactly one is), not P(C repairs).
                    e=math.exp(-abs(d))
                    prob=(1./(1.+e)) if d>=0 else (e/(1.+e))
                    nll=(max(d,0.)+math.log1p(e))-int(rc)*d
                    direction[tier+'/'+arm].update(n=1,correct=int((d>0)==rc),nll=nll,brier=(prob-int(rc))**2)
                m0=row['init'][j]
                tag=('new_found' if row['offers'][T][j]==chal else 'new_missed') if rc else (
                    'old_kept' if row['offers'][T][j]==inc else 'old_lost')
                if tag not in examples:
                    examples[tag]=dict(source=i,r=r,tier=tier,goal=g,cohort=co,B=base['z'],I=inc,C=chal,
                        I_executed=paths[1,inc]['rc']['executed'],C_executed=paths[1,chal]['rc']['executed'],
                        I_outcome=paths[1,inc]['z'],C_outcome=paths[1,chal]['z'],initial=m0,
                        offered=row['offers'][T][j],adopted=row['chosen'][T][j],delta=row['delta'][T][j])
        bl=None
        return now,gate_labels

    with gzip.open(R/f'{i}.jsonl.gz','rt',encoding='utf8') as f:
        for ln in f:
            r=json.loads(ln)
            ev=r['ev']
            if ev=='origin':
                assert origin is None and r['i']==i
                origin=r
            elif ev=='open':
                close()
                ph,ids=r['ph'],r['ids']
                assert not ph.startswith('blind') or kept is not None
                assert not r['panel'] and len(set(ids))==len(ids) and not tape.intersection(ids)
                assert all(t in (0,1,-1) for t in r['slot'])
                tape.update(ids)
                phases[ph]['open']+=len(ids)
                ix={h:j for j,h in enumerate(ids)}
                wanted=[h for j,h in enumerate(ids) if ph!='practice' or r['slot'][j]==1 or (r['slot'][j]==0 and r['planned'][j]<0)]
                bl=dict(r,index=ix,wanted=wanted,paths=defaultdict(dict))
            elif ev=='arrive':
                assert r['ph']==bl['ph'] and r['ids']==bl['wanted'] and not bl['paths']
                bl['arrival']=r
                bl['reached']={h:j for j,h in enumerate(r['ids'])}
                phases[r['ph']]['reached']+=len(r['ids'])
                phases[r['ph']]['eligible']+=sum(co>=0 for co in r['cohort'])
            elif ev in ('practice_seal','seal'):
                assert ev==('practice_seal' if bl['ph']=='practice' else 'seal') and not bl['paths'] and r['ph']==bl['ph']
                bl['sel']=check_book(r,bl)
                bl['book']=r
            elif ev=='path':
                ph,rid=r['ph'],r['r']
                assert ph==bl['ph'] and 'book' in bl
                views=bl['paths'][rid]
                key=check_path(r,bl['op'][bl['index'][rid]],bl['arrival']['obs'][bl['reached'][rid]],views)
                assert key not in views and (key is None)==(not views)
                views[key]=r
                phases[ph].update(episodes=1,steps=len(r['tr']))
            elif ev=='fit':
                assert bl['ph']=='practice'
                now,gate=close()
                total_direction.update(now)
                assert r['count']==phases['practice']['open'] and r['gate_labels']==gate and r['bill']==bill
                for m in 'TU':
                    s=r['rank'][m]
                    assert s['new']==now[m] and s['n']==total_direction[m]
                    assert s['steps']==(C['rank_steps'] if s['n'] else 0)
                    assert math.isfinite(s['loss']) if s['n'] else s['loss'] is None
                assert math.isfinite(r['gate_loss']) if sum(gate) else r['gate_loss'] is None
                if r['count'] in C['stages']:
                    curve.append(dict(count=r['count'],rank=r['rank'],bill=r['bill'],kinds=dict(kinds)))
            elif ev=='keep':
                close()
                assert r['values']==val
                kept=T if val[T]>val['I'] else 'I'
                assert kept==r['keep']
            elif ev=='end':
                close()
                end=r
            else:
                raise ValueError(ev)
    assert end['bill']==bill and end['keep']==kept and end['cost']=={z:sum(p[z] for p in phases.values()) for z in ('episodes','steps')}
    assert phases['practice']['open']==LAST and phases['practice']['reached']==bill['B']['episodes']
    assert len(curve)==len(C['stages']) and phases['practice']['eligible']==kinds['eligible']
    assert phases['practice']['episodes']==bill['B']['episodes']+3*kinds['pair']-kinds['uniform_hit']+kinds['check']
    for ph,(_,n) in C['banks'].items():
        if not ph.startswith('practice'):
            assert phases[ph]['open']==phases[ph]['reached']==n*len(C['zones'])
    fixed_expect=sum(v['n_switch']*(v['ec']-v['ei'])/v['n'] for v in random_cells.values() if v['n'])
    return dict(i=i,world=origin['world'],phases=phases,practice=kinds,bill=bill,curve=curve,keep=kept,
                validation=val,support=measure,policy=stats,offer=cover,direction=direction,examples=examples,
                random_expected_coverage_delta=fixed_expect,cost=end['cost'])

def main():
    native=read(R/'exit.json')
    assert native['complete'] and native['done']==C['sources']
    for rel,d in read(R/'start.json')['pins'].items():
        assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==d
    with ProcessPoolExecutor(max_workers=C['workers']) as p:
        rows=list(p.map(verify,C['sources']))
    assert native['cost']==sum((Counter(r['cost']) for r in rows),Counter())
    sums={}
    for k in ('phases','bill','support','policy','offer','direction'):
        sums[k]=defaultdict(Counter)
        for d in rows:
            for g,b in d[k].items():
                sums[k][g].update(b)
        if k in ('policy','offer'):
            for arm in (ARM if k=='policy' else A):
                c=sums[k]['combined/'+arm]
                c.update(sums[k]['near/'+arm])
                c.update(sums[k]['tight/'+arm])
                if k=='policy':
                    assert c['vsS']==c['new_rescue']-c['new_harm'] if arm!='B' else True
                else:
                    assert c['covered']-c['gained']+c['lost']==sum(r['support'][t]['old_only']+r['support'][t]['both'] for r in rows for t in ('near','tight'))
    sums['practice']=sum((Counter(r['practice']) for r in rows),Counter())
    sums['random_expected_coverage_delta']=sum(r['random_expected_coverage_delta'] for r in rows)
    support=sum((Counter(x) for x in sums['support'].values()),Counter())
    sums['bottleneck']={}
    for arm in ('I','C','M0',T,U,'W'):
        b=sums['offer']['combined/'+arm]
        actual=sums['policy']['combined/'+arm]['new_rescue']
        # Disjoint on actual full-menu branches. Not a reward or a fitted label.
        parts=dict(feasible=support['any'],outside_pair=support['other_only'],
            offered_wrong_within_pair=b['new_missed']+b['lost'],not_used=b['missed_by_use'],used=actual)
        assert sum(v for k,v in parts.items() if k!='feasible')==parts['feasible']
        sums['bottleneck'][arm]=parts
    pol=('n','sent','physical','new','new_rescue','new_harm','vsS','timely','intact','both')
    offer=('n','changed','covered','gained','lost','old_saved','new_missed','novel_sent','incumbent_only_sent',
        'fixed_initial','broke_initial','fixed_uniform','broke_uniform','harm_if_sent','missed_by_offer','missed_by_use','true_bid','changed_from_start')
    for file,kind,arms,cols in [('comparison.csv','policy',ARM,pol),('replacements.csv','offer',A,offer)]:
        with (E/file).open('x',encoding='utf-8-sig',newline='') as f:
            w=csv.writer(f)
            w.writerow(['tier','arm',*cols])
            for tier in ('near','tight','combined'):
                for arm in arms:
                    w.writerow([tier,arm,*(sums[kind][tier+'/'+arm][q] for q in cols)])
    with (E/'results.json').open('x',encoding='utf8') as f:
        json.dump(dict(native=native,combined=sums,sources=rows),f,indent=2,ensure_ascii=False,allow_nan=False)
    print('Verified',native['cost'],'pair sites',sums['practice']['pair'],'checks',sums['practice']['check'])

if __name__=='__main__':
    main()
