"""Read-only verification and paired scorekeeping from actual recorded branches."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

E = Path(__file__).resolve().parent
R = E / 'run1'
ROOT = E.parents[2]

def read(f):
    return json.loads(f.read_text(encoding='utf-8'))

C = read(E / 'contract.json')
LAST = C['stages'][-1]
DRAFTS = tuple(m + a for m in 'DMJ' for a in 'TU')
FINAL = tuple(s + str(LAST) for s in DRAFTS)
KEEP = ('K', 'P', 'S', 'O', *FINAL)

def effect(z, y, g):
    if z & ~y:
        return -1
    return int(bool((~z) & y & g))

def play(t, action):
    return None if action is None or action < 0 else (t, action)

def action_path(row):
    return tuple(s[2] for s in row['tr'])

def physical(left, right):
    same = action_path(left) == action_path(right)
    if same:
        assert left['tr'] == right['tr'] and left['z'] == right['z']
    return not same

def check_path(row, before, reached, cache):
    rc, tr = row['rc'], row['tr']
    key = None if row['slot'] is None else tuple(row['slot'])
    t = rc['t']
    b = rc['b']
    assert (t == 1 and b is None) if key is None else (key == (t, b) and t in (0, 1))
    assert tr[0][:2] == before and tr[t][:3] == [rc['x'], rc['k'], rc['executed']]
    assert rc['submitted'] == (rc['k'] if b is None else b) and b != rc['k']
    assert all(step[0][0] == k for k, step in enumerate(tr))
    if t == 1:
        assert tr[1][:2] == reached
        if key is not None:
            assert tr[:1] == cache[None]['tr'][:1]
    z = int(not any(s[7] for s in tr) and not any(tr[-1][8])) + 2*int(not any(s[6] for s in tr))
    assert z == row['z']
    return key

def outcomes(cache, plans, a, y, g, sum_):
    b = cache[None]
    row = {k: cache[x] for k,x in plans.items()}
    vs = {k: effect(b['z'], r['z'], g) for k,r in row.items()}
    base = row['S']
    for k, r in row.items():
        n = vs[k]
        gap = n-vs['S']
        sum_[k].update(n=1, sent=int(plans[k] is not None), physical=int(physical(b, r)),
                       rescue=int(n==1), harm=int(n==-1), net=n, both=int(r['z']==3),
                       timely=int(bool(r['z']&1)), intact=int(bool(r['z']&2)), vsS=gap,
                       better_than_S=int(gap>0), worse_than_S=int(gap<0))
        if k in a:
            switch = plans[k] == y
            d, pred = vs.get(k, 0) - vs['S'], a[k]
            assert switch == (pred > 0.)
            sum_['revision/'+k].update(switch=int(switch), physical_switch=int(switch and physical(base, r)),
                improved=int(d>0), worsened=int(d<0), unchanged=int(switch and d==0),
                gross_gain=max(d,0), gross_loss=max(-d,0), net=d,
                expected_switch=pred if switch else 0.)
    return row, vs

def audit_source(i):
    seen = set()
    tab = defaultdict(Counter)
    clips = {}
    trial_bill = {s: Counter() for s in 'TU'}
    valid = Counter()
    joined = None
    kept = None
    pending = None
    end = None
    sealed = Counter()
    fits = []
    def close():
        nonlocal pending
        if pending is None:
            return
        assert pending.get('arrival') is not None
        phase = pending['ph']
        early, late = pending['early'], pending['arrival']['late']
        active = pending['active']
        observed = pending['paths']
        assert set(observed) == set(active)
        tier = phase.split('_')[-1]
        sums = defaultdict(Counter)
        for r in active:
            j = pending['idx'][r]
            t = pending['slot'][j]
            if t >= 0:
                tag, j0 = (early,j) if not t else (late,pending['reached'][r])
                orig, nominal, current, nominee = (tag[x][j0] for x in ('primary','nominal','incumbent','nominee'))
                assert 0 <= orig < 4 and 0 <= nominee < 4
                assert nominal not in (orig,nominee) and orig != nominee and current in (-1,orig)
                primary, alt, incumbent = (t,orig), (t,nominee), play(t,current)
            else:
                primary = alt = incumbent = None
            fact = observed[r]
            g = pending['goal'][j]
            assert g in (1,2)
            baseline = fact[None]['z']
            if phase == 'practice':
                rand = (t,tag['random'][j0])
                assert rand[1] == [x for x in range(4) if x not in (orig,nominal)][pending['bits'][j]]
                assert set(fact) == {None,primary,alt,rand}
                yi = effect(baseline,fact[incumbent]['z'],g)
                for s,k in zip('TU',(alt,rand)):
                    yc = effect(baseline, fact[k]['z'],g)
                    steps = sum(len(fact[x]['tr']) for x in (None,primary,k))
                    trial_bill[s].update(episodes=3, steps=steps)
                    tab['practice/'+s].update(n=1, incumbent_sent=int(incumbent is not None), positive=int(yc>yi),
                        negative=int(yc<yi), tie=int(yc==yi), gap=yc-yi,
                        distinct=int(physical(fact[incumbent],fact[k])), different_trial=int(alt!=rand),
                        candidate_rescue=int(yc==1), candidate_harm=int(yc==-1))
                continue
            drafts = FINAL if phase.startswith('validation') else tuple(a+str(s) for a in DRAFTS for s in C['stages'][1:])
            keys = ('S','P','O',*drafts)
            if t>=0:
                assert set(tag['choices']) == set(keys)
                assert set(tag['delta']) == {'O',*drafts}
                predicted = {a:group[j0] for a,group in tag['delta'].items()}
                assert all(math.isfinite(v) and abs(v)<=2 for v in predicted.values())
                picks = {a: play(t,group[j0]) for a,group in tag['choices'].items()}
                assert picks['S'] == incumbent
                assert picks['P'] in (None,primary)
                for a,d in predicted.items():
                    assert picks[a] == (alt if d>0 else incumbent)
                allowed = {None,primary,alt}
            else:
                predicted = {}
                picks = dict.fromkeys(keys)
                allowed = {None}
            ancestor = pending['older']
            picks['K'] = (play(0,ancestor[j]) if ancestor is not None else picks['P']) if joined['kept349'] != 'B' else None
            picks['B'] = None
            assert set(fact) == allowed | set(picks.values())
            if phase.startswith('validation'):
                for a in KEEP:
                    valid[a] += effect(baseline,fact[picks[a]]['z'],g)
                continue
            picks['retained'] = picks[kept]
            vals, scores = outcomes(fact,picks,predicted,alt,g,sums)
            if t>=0:
                yi = scores['S']
                yc = effect(baseline,fact[alt]['z'],g)
                d = yc-yi
                scope = 'advice' if incumbent is not None else 'original'
                sums['true_pair/'+scope].update({f'{yi},{yc}':1})
                sums['opportunity'].update(n=1, win=int(d>0), lose=int(d<0), tie=int(d==0), maxgain=max(d,0),
                    maxloss=max(-d,0), alias=int(not physical(fact[incumbent],fact[alt])), same_slot=int(fact[incumbent]['tr'][t][2]==fact[alt]['tr'][t][2]))
                sums['opportunity/'+scope].update(n=1, win=int(d>0), lose=int(d<0), tie=int(d==0))
                for a, pred in predicted.items():
                    chose = (picks[a]==alt)
                    sums['forecast/'+a].update(n=1,signed_error=pred-d,sqerror=(pred-d)**2,
                        positive_missed=int(d>0 and not chose), negative_avoided=int(d<0 and not chose),
                        wrong_positive=int(d<0 and chose), actual_delta=d)
                    sums['scope/'+scope+'/'+a].update(n=1, switches=int(chose), net=d if chose else 0,
                        up=int(chose and d>0), down=int(chose and d<0))
                dt = 'DT'+str(LAST)
                switches = {a: picks[a]==alt for a in ('O',dt,'MT'+str(LAST))}
                flags = {
                    'learned_keep': d<0 and switches['O'] and not switches[dt],
                    'learned_switch': d>0 and not switches['O'] and switches[dt],
                    'removed_good_old': d>0 and switches['O'] and not switches[dt],
                    'introduced_error': d<0 and not switches['O'] and switches[dt],
                }
                for kind, yes in flags.items():
                    if yes and tier+'/'+kind not in clips:
                        clips[tier+'/'+kind]=dict(r=r, slot=t, g=g, base=baseline, first=fact[primary]['z'],
                            default=fact[incumbent]['z'], challenger=fact[alt]['z'], inc=incumbent, alt=alt, delta=d,
                            switches=switches, estimates={a: predicted[a] for a in switches})
            for a in ('DT'+str(LAST),'MT'+str(LAST),'JT'+str(LAST),'DU'+str(LAST),'retained'):
                for b in ('S','O','P','K',*FINAL):
                    if a==b:
                        continue
                    diff = scores[a]-scores[b]
                    sums['paired/'+a+'-'+b].update(n=1, better=int(diff>0), worse=int(diff<0),
                        net=diff, both=int(vals[a]['z']==3)-int(vals[b]['z']==3),
                        changed=int(picks[a]!=picks[b]), physical=int(physical(vals[a],vals[b])))
        for k,v in sums.items():
            tab[tier+'/'+k].update(v)
        pending = None
    with gzip.open(R / f'{i}.jsonl.gz', 'rt', encoding='utf-8') as f:
        for line in f:
            x = json.loads(line)
            e = x['ev']
            if e=='origin':
                assert joined is None
                joined = x
            elif e=='open':
                close()
                ids = x['ids']
                assert not (set(ids)&seen) and len(set(ids))==len(ids)
                assert not x['ph'].startswith('held') or kept is not None
                assert all(t in (-1,0,1) for t in x['slot'])
                seen.update(ids)
                active = [r for j,r in enumerate(ids) if x['ph']!='practice' or x['slot'][j]>=0]
                pending = dict(x, idx={r:j for j,r in enumerate(ids)}, active=active, paths=defaultdict(dict))
                sealed.update({x['ph']+'_opens':len(ids),x['ph']+'_runs':len(active)})
            elif e=='arrive':
                assert 'arrival' not in pending and x['ph']==pending['ph'] and not pending['paths']
                assert pending['active']==x['ids']
                pending['arrival']=x
                pending['reached']={r:j for j,r in enumerate(x['ids'])}
            elif e=='path':
                r=x['r']
                assert x['ph']==pending['ph'] and r in pending['reached']
                p0=pending['idx'][r]
                p1=pending['reached'][r]
                d=pending['paths'][r]
                key=check_path(x,pending['op'][p0],pending['arrival']['obs'][p1],d)
                assert key not in d and (key is None)==(not d)
                d[key]=x
                tab['cost/'+x['ph']].update(episodes=1,steps=len(x['tr']))
            elif e=='fit':
                assert pending['ph']=='practice' and x['pairs']==len(pending['active'])
                close()
                assert x['bill']==trial_bill and x['count']==sealed['practice_opens']
                assert set(x['loss'])==set(DRAFTS) and all(math.isfinite(v) for v in x['loss'].values())
                fits.append(dict(count=x['count'],pairs=x['pairs'],bill=x['bill'],loss=x['loss']))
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
    assert end['bill']==trial_bill and end['keep']==kept
    assert end['cost']==sum((v for k,v in tab.items() if k.startswith('cost/')),Counter())
    assert trial_bill['T']['episodes']==trial_bill['U']['episodes']==3*sealed['practice_runs']
    assert len(fits)*C['block']==C['stages'][-1]==sealed['practice_opens']
    for phase,(start,size) in C['banks'].items():
        if phase.startswith('practice'):
            continue
        assert sealed[phase+'_opens']==sealed[phase+'_runs']==len(C['zones'])*size
    return dict(i=i,world=joined['world'],fits=fits,keep=kept,valid=valid,bill=trial_bill,sealed=sealed,
                cost=end['cost'],metrics=tab,examples=clips)

def write_comparison(sums):
    columns = ('n','sent','physical','rescue','harm','net','both','timely','intact','vsS')
    with (E/'comparison.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['tier','arm',*columns])
        for scope in ('near','tight','combined'):
            tiers = ('near','tight') if scope=='combined' else (scope,)
            base = sum(sums[t+'/S']['net'] for t in tiers)
            for k in ('B','K','P','S','O',*(a+str(s) for a in DRAFTS for s in C['stages'][1:]),'retained'):
                v = {col:sum(sums[t+'/'+k][col] for t in tiers) for col in columns}
                assert v['vsS']==v['net']-base and v['net']==v['rescue']-v['harm']
                w.writerow([scope,k,*[v[col] for col in columns]])

def main():
    native=read(R/'exit.json')
    assert native['complete'] and native['done']==C['sources']
    for f,s in read(R/'start.json')['pins'].items():
        assert hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==s
    with ProcessPoolExecutor(max_workers=C['workers']) as pool:
        rows=list(pool.map(audit_source,C['sources']))
    assert sum((Counter(s['cost']) for s in rows),Counter())==native['cost']
    sums=defaultdict(Counter)
    for r in rows:
        for k,v in r['metrics'].items():
            sums[k].update(v)
    write_comparison(sums)
    with (E/'results.json').open('x',encoding='utf-8') as f:
        json.dump(dict(native=native,sources=rows,pooled=sums),f,ensure_ascii=False,indent=2,allow_nan=False)
    print('verified',native['cost'],dict(sum((Counter(s['sealed']) for s in rows),Counter())),flush=True)

if __name__=='__main__':
    main()
