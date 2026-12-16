"""Independent arithmetic and chronology audit; never run the environment."""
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
FIXED=('X','U4','R5','Z')
CURVES=tuple(a+str(t) for t in C['stages'] for a in 'GVE')
KEEP=('S','K','P',*FIXED,*(a+str(LAST) for a in 'GVE'))
ARMS=('B','S','K','P',*FIXED,*CURVES,'GM','EM','retained')

def planned(book,block):
    js,ix=positions(book,block)
    a=block['arrival']
    tag=[(a['cohort'][j],block['goal'][block['index'][a['ids'][j]]]) for j in js]
    assert all(len(book[z])==len(js) for z in ('move','initial','grid','start_safe'))
    for q,j in enumerate(js):
        allowed=[z for z in range(4) if z!=a['nominal'][j]]
        ref=book['reference'][q]
        g=book['grid'][q]
        assert len(g)==len(book['start_safe'][q])==4
        assert book['move'][q]==preferred([probs(p)[2] for p in g],allowed,ref)
        assert book['initial'][q]==preferred(book['start_safe'][q],allowed,ref)
    names=defaultdict(dict)
    seen=[]
    for p in book['plan']:
        m=p['members']
        g,v=p['G'],p['V']
        assert sorted(s for s in (g,v) if s is not None)==sorted(m)
        assert len(m) in (1,2) and len({tag[j] for j in m})==1
        seen.extend(m)
        if g is None:
            assert p['alternate'] is None
        else:
            assert p['alternate'] in range(4) and p['alternate'] not in (a['nominal'][js[g]],book['reference'][g])
            names['G'][book['ids'][g]]=p
        if v is None:
            assert p['checked'] is p['uniform'] is None
        else:
            assert p['checked']==book['move'][v]
            assert p['uniform'] in range(4) and p['uniform']!=a['nominal'][js[v]]
            names['V'][book['ids'][v]]=p
    assert sorted(seen)==list(range(len(js))) and not set(names['G'])&set(names['V'])
    return ix,names

def sealed(book,block):
    js,ix=positions(book,block)
    a=block['arrival']
    blind=book['ph'].startswith('blind')
    ts=C['stages'] if blind else [LAST]
    keys={*FIXED,*(c+str(t) for t in ts for c in 'GVE')}
    assert set(book['prob'])==keys
    assert set(book['chosen'])==set(book['offers'])==keys|({'GM','EM'} if blind else set())
    assert set(book['grids'])=={'Z','R5',*(('G'+str(t)) for t in ts)}
    assert all(len(w)==len(js) for w in (*book['prob'].values(),*book['offers'].values(),*book['chosen'].values(),*book['grids'].values()))
    val={k:[value(probs(p)) for p in bands] for k,bands in book['prob'].items()}
    op=book['offers']
    for q,j in enumerate(js):
        ref=book['reference'][q]
        menu=[m for m in range(4) if m!=a['nominal'][j]]
        assert op['X'][q]==a['fixed'][j] and op['U4'][q]==ref
        for k,w in book['grids'].items():
            d=w[q]
            assert len(d)==4
            m=preferred([probs(x)[2] for x in d],menu,ref)
            assert op[k][q]==m and book['prob'][k][q]==d[m]
        for t in ts:
            k=str(t)
            assert op['G'+k][q]==op['V'+k][q]==op['E'+k][q]
        assert all(book['chosen'][k][q]==(d[q]>0.) for k,d in val.items())
        if blind:
            assert op['G'+str(LAST)][q]==op['GM'][q]==op['EM'][q]
    if blind:
        perm=book['perm']
        assert sorted(perm)==list(range(len(js)))
        for tag in (0,1):
            sites=[q for q in perm if a['cohort'][js[q]]==tag]
            n=sum(book['chosen']['V'+str(LAST)][q] for q in sites)
            for arm,orig in [('GM','G'),('EM','E')]:
                expect=sorted(sites,key=val[orig+str(LAST)].__getitem__,reverse=True)[:n]
                assert set(expect)=={q for q in sites if book['chosen'][arm][q]}
    else:
        assert book['perm'] is None
    return ix

def verify(i):
    stats=defaultdict(Counter)
    counts,valid=Counter(),Counter()
    paid={a:Counter() for a in 'BGVE'}
    seen,examples=set(),{}
    fits=[]
    origin=block=kept=end=None

    def close():
        nonlocal block
        if block is None:
            return None
        a,paths,book,ph=(block[k] for k in ('arrival','paths','book','ph'))
        assert set(paths)==set(a['ids'])
        labels={q:[0,0,0] for q in ('G0','G1','V','E')}
        for q,r in enumerate(a['ids']):
            k=block['index'][r]
            t,g=block['slot'][k],block['goal'][k]
            n,co=a['nominal'][q],a['cohort'][q]
            assert g in (1,2) and n==a['obs'][q][1]
            assert co==(0 if t==0 and block['planned'][k]<0 else 1 if t==1 and a['planned'][q]<0 else -1)
            f=paths[r]
            b=f[None]
            j=block['select'].get(r)
            assert (j is not None)==(co>=0)
            if ph=='practice':
                gp=block['roles']['G'].get(r)
                vp=block['roles']['V'].get(r)
                keys={None}
                paid['B'].update(episodes=1,steps=len(b['tr']))
                if gp:
                    keys|={(1,book['reference'][j]),(1,gp['alternate'])}
                    for name,z in [('G0',book['reference'][j]),('G1',gp['alternate'])]:
                        h=f[1,z]
                        u=effect(b['z'],h['z'],g)
                        labels[name][u+1]+=1
                        paid['G'].update(episodes=1,steps=len(h['tr']))
                    paid['G'].update(positions=1)
                if vp:
                    keys|={(1,vp['checked']),(1,vp['uniform'])}
                    changed=book['move'][j]!=book['initial'][j]
                    equal=vp['checked']==vp['uniform']
                    stats['practice/reviewer'].update(n=1,proposal_changed=int(changed),same_request=int(equal),
                        changed_same_request=int(changed and equal),different=int(not equal))
                    for name,key in [('V','checked'),('E','uniform')]:
                        h=f[1,vp[key]]
                        u=effect(b['z'],h['z'],g)
                        labels[name][u+1]+=1
                        paid[name].update(episodes=1,steps=len(h['tr']),positions=1)
                        stats['practice/'+name].update(n=1,rescue=int(u==1),harm=int(u==-1),
                            current_proposal=int(vp[key]==book['move'][j]),
                            verified_changed=int(changed and vp[key]==book['move'][j]))
                assert set(f)==keys
                continue
            S=play(t,block['planned'][k] if t==0 else a['planned'][q]) if t>=0 else None
            P=play(t,block['primary'][k] if t==0 else a['choice_P'][q]) if t>=0 else None
            sb=block['older']
            K=None if origin['kept349']=='B' else (play(0,sb[k]) if sb is not None else P)
            assert j is None or S is None
            keys0={arm:(1,book['offers'][arm][j]) if j is not None and use[j] else S for arm,use in book['chosen'].items()}
            keys0.update(B=None,S=S,K=K,P=P)
            wants=set(keys0.values())
            extra={(1,z) for z in range(4) if z!=n} if ph.startswith('blind') and j is not None else set()
            assert set(f)==wants|extra
            u={arm:effect(b['z'],f[z]['z'],g) for arm,z in keys0.items()}
            if ph.startswith('validation'):
                for arm in KEEP:
                    valid[arm]+=u[arm]
                continue
            tier=ph.split('_')[-1]
            keys0['retained']=keys0[kept]
            u['retained']=u[kept]
            for arm,z in keys0.items():
                h=f[z]
                stats[tier+'/'+arm].update(n=1,sent=int(z is not None),physical=int(physical(b,h)),
                    rescue=int(u[arm]==1),harm=int(u[arm]==-1),net=u[arm],vsS=u[arm]-u['S'],
                    both=int(h['z']==3),timely=int(bool(h['z']&1)),intact=int(bool(h['z']&2)),
                    new=int(j is not None and z is not None),new_rescue=int(j is not None and u[arm]==1),
                    new_harm=int(j is not None and u[arm]==-1))
            if j is not None:
                w={z[1]:effect(b['z'],f[z]['z'],g) for z in extra}
                old=book['offers']['Z'][j]
                stats[tier+'/support'].update(n=1,available=int(1 in w.values()),extra=len(extra-wants),
                    extra_steps=sum(len(f[z]['tr']) for z in extra-wants))
                for arm,m in book['offers'].items():
                    z=m[j]
                    y=w[z]
                    take=book['chosen'][arm][j]
                    stats[tier+'/proposal/'+arm].update(n=1,covered=int(y==1),harm=int(y==-1),actual_use=int(take),
                        used_repair=int(take and y==1),missed_proposal=int(y!=1 and 1 in w.values()),
                        missed_use=int(not take and y==1),used_harm=int(take and y==-1),
                        changed=int(z!=old),physical_change=int(physical(f[1,z],f[1,old])),
                        gained_repair=int(y==1 and w[old]!=1),lost_repair=int(y!=1 and w[old]==1))
                    if arm in book['prob']:
                        p=book['prob'][arm][j]
                        stats[tier+'/prob/'+arm].update(n=1,brier=sum((x-int(l==y+1))**2 for l,x in enumerate(p)),
                            expected_rescue=p[2] if take else 0.,expected_harm=p[0] if take else 0.)
                for t1 in C['stages']:
                    ver='G'+str(t1)
                    src=book['offers'][ver][j]
                    y=w[src]
                    changed=src!=old
                    prior=book['chosen'][ver][j]
                    rot='changed' if changed else 'same'
                    stats[tier+'/shift/'+str(t1)].update(n=1,changed=int(changed),changed_gain=int(changed and y==1),
                        changed_harm=int(changed and y==-1),original_gain=int(not changed and y==1))
                    for name in ['V'+str(t1),'E'+str(t1)]+(['GM','EM'] if t1==LAST else []):
                        now=book['chosen'][name][j]
                        assert src==book['offers'][name][j]
                        suffix='neutral' if now!=prior else 'stable'
                        if now!=prior and y!=0:
                            suffix=('good_added' if y==1 else 'harm_added') if now else ('good_lost' if y==1 else 'harm_avoided')
                        for p0 in ('all',rot):
                            T=tier+'/revision/'+p0+'/'+name
                            stats[T].update(n=1,calls_changed=int(now!=prior),net=(int(now)-int(prior))*y,
                                took=int(now),rescued=int(now and y==1),harmed=int(now and y==-1),
                                prior_took=int(prior),prior_rescued=int(prior and y==1),prior_harmed=int(prior and y==-1))
                            stats[T][suffix]+=1
                        if changed and name=='V'+str(LAST) and suffix not in ('stable','neutral') and suffix not in examples:
                            examples[suffix]=dict(r=r,tier=tier,cohort=co,g=g,initial_move=old,current_move=src,
                                real=w,executed=f[1,src]['tr'][1][2],base=b['z'],outcome=f[1,src]['z'],
                                before=book['prob'][ver][j],after=book['prob'][name][j])
            ver='V'+str(LAST)
            pairs=[(ver,a0) for a0 in ('S','Z','R5','U4','G'+str(LAST),'E'+str(LAST),'GM','EM')]
            pairs+=[('E'+str(LAST),'G'+str(LAST)),('retained','S'),('G'+str(LAST),'Z')]
            for left,right in pairs:
                stats[tier+'/paired/'+left+'-'+right].update(n=1,better=int(u[left]>u[right]),worse=int(u[left]<u[right]),
                    net=u[left]-u[right],different=int(keys0[left]!=keys0[right]),both=int(f[keys0[left]]['z']==3)-int(f[keys0[right]]['z']==3))
        block=None
        return labels

    with gzip.open(R/f'{i}.jsonl.gz','rt',encoding='utf8') as f:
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
                block=dict(row,index={r:j for j,r in enumerate(ids)},wanted=wanted,paths=defaultdict(dict))
                counts[ph+'_open']+=len(ids)
            elif e=='arrive':
                assert row['ph']==block['ph'] and row['ids']==block['wanted'] and not block['paths']
                block['arrival']=row
                block['reached']={r:j for j,r in enumerate(row['ids'])}
                counts[row['ph']+'_reached']+=len(row['ids'])
                counts[row['ph']+'_eligible']+=sum(c>=0 for c in row['cohort'])
            elif e in ('practice_seal','seal'):
                assert row['ph']==block['ph'] and not block['paths']
                block['book']=row
                if e=='practice_seal':
                    assert block['ph']=='practice'
                    block['select'],block['roles']=planned(row,block)
                else:
                    assert block['ph']!='practice'
                    block['select']=sealed(row,block)
            elif e=='path':
                ph,r=row['ph'],row['r']
                assert ph==block['ph'] and 'book' in block
                j,q=block['index'][r],block['reached'][r]
                x=block['paths'][r]
                z=check_path(row,block['op'][j],block['arrival']['obs'][q],x)
                assert z not in x and (z is None)==(not x)
                x[z]=row
                stats['cost/'+ph].update(episodes=1,steps=len(row['tr']))
            elif e=='fit':
                assert block['ph']=='practice'
                labels=close()
                assert row['effects']==labels and row['bill']==paid
                assert row['count']==counts['practice_open'] and all(math.isfinite(z) for z in row['loss'].values())
                fits.append(dict(count=row['count'],bill=row['bill'],effects=labels,loss=row['loss'],
                                 reviewer=dict(stats['practice/reviewer'])))
            elif e=='keep':
                close()
                assert row['values']==valid
                kept=max(KEEP,key=valid.get)
                assert kept==row['keep']
            elif e=='end':
                close()
                end=row
            else:
                raise ValueError(e)
    v=stats['practice/reviewer']
    assert end['keep']==kept and end['bill']==paid
    assert paid['B']['episodes']==counts['practice_reached']
    assert paid['G']['positions']+v['n']==counts['practice_eligible']
    assert paid['G']['episodes']==2*paid['G']['positions']
    assert paid['V']['positions']==paid['V']['episodes']==paid['E']['positions']==paid['E']['episodes']==v['n']
    assert stats['cost/practice']['episodes']==sum(x['episodes'] for x in paid.values())-v['same_request']
    assert end['cost']==sum((Counter(d) for k,d in stats.items() if k.startswith('cost/')),Counter())
    assert counts['practice_open']==LAST==len(fits)*C['block']
    for ph,(_,n) in C['banks'].items():
        if not ph.startswith('practice'):
            assert counts[ph+'_open']==counts[ph+'_reached']==n*len(C['zones'])
    return dict(i=i,world=origin['world'],keep=kept,valid=valid,bill=paid,cost=end['cost'],counts=counts,
                fits=fits,stats=stats,examples=examples)

def combine(data,tiers,name,fields):
    return {k:sum(data[t+'/'+name][k] for t in tiers) for k in fields}

def tables(data):
    keys=('n','sent','rescue','harm','net','vsS','both','timely','intact','physical','new','new_rescue','new_harm')
    with (E/'comparison.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['tier','arm',*keys])
        for tier in ('near','tight','combined'):
            scope=('near','tight') if tier=='combined' else (tier,)
            base=combine(data,scope,'S',('net',))['net']
            for arm in ARMS:
                q=combine(data,scope,arm,keys)
                assert q['net']==q['rescue']-q['harm'] and q['vsS']==q['net']-base
                w.writerow([tier,arm,*q.values()])
    keys=('n','calls_changed','took','rescued','harmed','prior_took','prior_rescued','prior_harmed',
          'good_added','harm_avoided','good_lost','harm_added','neutral','net')
    with (E/'revisions.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['tier','proposal_subset','arm',*keys])
        for tier in ('near','tight','combined'):
            scope=('near','tight') if tier=='combined' else (tier,)
            for tag in ('all','changed','same'):
                for arm in [a for a in CURVES if a[0] in 'VE']+['GM','EM']:
                    q=combine(data,scope,'revision/'+tag+'/'+arm,keys)
                    assert q['net']==q['good_added']+q['harm_avoided']-q['good_lost']-q['harm_added']
                    assert q['net']==q['rescued']-q['harmed']-q['prior_rescued']+q['prior_harmed']
                    assert q['calls_changed']==sum(q[k] for k in keys[8:13])
                    w.writerow([tier,tag,arm,*q.values()])

def main():
    n=read(R/'exit.json')
    assert n['complete'] and n['done']==C['sources']
    for rel,h in read(R/'start.json')['pins'].items():
        assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==h
    with ProcessPoolExecutor(max_workers=C['workers']) as pool:
        rows=list(pool.map(verify,C['sources']))
    assert n['cost']==sum((Counter(u['cost']) for u in rows),Counter())
    s=defaultdict(Counter)
    for u in rows:
        for k,d in u['stats'].items():
            s[k].update(d)
    tables(s)
    with (E/'results.json').open('x',encoding='utf8') as f:
        json.dump(dict(native=n,sources=rows,pooled=s),f,indent=2,ensure_ascii=False,allow_nan=False)
    print('verified',n['cost'],dict(sum((Counter(u['counts']) for u in rows),Counter())))

if __name__=='__main__':
    main()
