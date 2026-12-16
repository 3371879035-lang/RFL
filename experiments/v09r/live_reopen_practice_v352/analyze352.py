"""Read only stored native paths and their sealed decisions; never replay the environment."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

E = Path(__file__).resolve().parent
ROOT = E.parents[2]
R = E/'run1'
sys.path.insert(0,str(E.parent/'paired_revision_learning_v351'))
from analyze351 import read, effect, check_path, play, physical

C = read(E/'contract.json')
FINAL = C['stages'][-1]
VIEWS = 'HXL'
FINAL_KEYS = tuple(a+str(FINAL) for a in VIEWS)
KEEP = ('K','P','S','O',*FINAL_KEYS)
MATCHED = ('Hmatch','Xmatch','R','H12','X12','L12','R12')
OPP = ('defer','wait')

def receipt_from_trace(path):
    a = path['tr'][0]
    return [a[2],a[4],a[5]-a[0][1],a[6],a[7]]

def check_seal(x, arrival, held):
    ids = [r for r,c in zip(arrival['ids'],arrival['cohort']) if c>=0]
    groups = [c for c in arrival['cohort'] if c>=0]
    assert ids==x['ids']
    forecasts, picks = x['forecast'], x['choices']
    keys = {'O',*(a+str(z) for z in (C['stages'] if held else (FINAL,)) for a in VIEWS)}
    assert set(forecasts)==keys and set(picks)==keys | (set(MATCHED) if held else set())
    assert all(len(a)==len(ids) for a in (*forecasts.values(),*picks.values()))
    sc = {}
    for k, values in forecasts.items():
        assert all(len(p)==3 and min(p)>=0 and all(math.isfinite(u) for u in p) and abs(sum(p)-1)<2e-6 for p in values)
        raw = [p[2]-p[0] for p in values]
        sc[k] = raw if k=='O' else [struct.unpack('f',struct.pack('f',z))[0] for z in raw]
        assert picks[k]==[s>0 for s in sc[k]]
    if held:
        order = x['perm']
        assert sorted(order)==list(range(len(ids)))
        for o in (0,1):
            seq = [j for j in order if groups[j]==o]
            n = sum(picks['L'+str(FINAL)][j] for j in seq)
            m = len(seq)//8
            expect = dict(R=seq[:n],R12=seq[:m])
            for v in VIEWS:
                rank = sorted(seq,key=lambda j:sc[v+str(FINAL)][j],reverse=True)
                expect[v+'12'] = rank[:m]
                if v!='L':
                    expect[v+'match'] = rank[:n]
            for key, selected in expect.items():
                assert set(selected)=={j for j in seq if picks[key][j]}
    else:
        assert x['perm'] is None
    return {r:j for j,r in enumerate(ids)}

def verify(i):
    seen = set()
    stats = defaultdict(Counter)
    examples = {}
    fits = []
    bill = Counter()
    valid = Counter()
    phase_count = Counter()
    frames = defaultdict(lambda: defaultdict(dict))
    origin = block = end = kept = None

    def close():
        nonlocal block
        if block is None:
            return None
        a = block['arrival']
        cache = block['paths']
        assert set(cache)==set(a['ids'])
        ph = block['ph']
        for q,r in enumerate(a['ids']):
            j = block['index'][r]
            f = cache[r]
            b = f[None]
            g = block['goal'][j]
            assert g in (1,2) and a['receipt'][q]==receipt_from_trace(b)
            t, c = block['slot'][j], a['cohort'][q]
            assert c==(0 if t==0 and block['planned'][j]<0 else 1 if t==1 and a['planned'][q]<0 else -1)
            assert 0<=a['nominee'][q]<4 and a['nominee'][q] not in (a['nominal'][q],a['primary'][q])
            alt = (1,a['nominee'][q]) if c>=0 else None
            if ph=='practice':
                assert set(f)=={None,alt}
                bill.update(episodes=len(f),steps=sum(len(z['tr']) for z in f.values()))
                if c>=0:
                    u = effect(b['z'],f[alt]['z'],g)
                    label[u+1] += 1
                    bill.update(paired=1)
                    stats['practice/'+OPP[c]].update(n=1,rescue=int(u==1),harm=int(u==-1),net=u)
                continue
            s = None if t<0 else play(t,block['planned'][j] if t==0 else a['planned'][q])
            assert (c>=0) == (r in block['selection'])
            assert c<0 or s is None
            p = None if t<0 else play(t,block['primary'][j] if t==0 else a['choice_P'][q])
            k0 = block['older']
            k = None if origin['kept349']=='B' else play(0,k0[j]) if k0 is not None else p
            cols = dict(B=None,K=k,P=p,S=s)
            ix = block['selection'].get(r)
            picks = block['seal']['choices']
            cols.update({arm:alt if ix is not None and choose[ix] else s for arm,choose in picks.items()})
            assert set(f)=={alt,*cols.values()}
            vals = {n:effect(b['z'],f[v]['z'],g) for n,v in cols.items()}
            if ph.startswith('validation'):
                for arm in KEEP:
                    valid[arm] += vals[arm]
                continue
            tier = ph.split('_')[-1]
            cols['retained'] = cols[kept]
            vals['retained'] = vals[kept]
            for arm, x in cols.items():
                z, u = f[x], vals[arm]
                stats[tier+'/'+arm].update(n=1,sent=int(x is not None),physical=int(physical(b,z)),
                    rescue=int(u==1),harm=int(u==-1),net=u,both=int(z['z']==3),
                    timely=int(bool(z['z']&1)),intact=int(bool(z['z']&2)),vsS=u-vals['S'])
            if ix is not None:
                z = f[alt]
                u = effect(b['z'],z['z'],g)
                s0 = tier+'/eligible/'+OPP[c]+'/'
                opening, arriving = block['op'][j], a['obs'][q]
                before, after = opening[0], arriving[0]
                prev = a['receipt'][q]
                lost = before[8] & ~after[8]
                stats[tier+'/receipt_overlap'].update(n=1,heat=int(prev[2]==after[1]-before[1]),
                    damage=int(prev[3]==bool(lost&2)),miss=int(prev[4]==bool(lost&1)))
                key = (tuple(before),opening[1],tuple(after),arriving[1],g,alt[1],c)
                frames[tier][key].setdefault(tuple(prev),Counter())[u] += 1
                stats[s0+'all'].update(n=1,rescue=int(u==1),harm=int(u==-1),neutral=int(u==0),
                    same_path=int(not physical(b,z)),executed_changed=int(b['tr'][1][2]!=z['tr'][1][2]))
                for arm, decide in picks.items():
                    if decide[ix]:
                        stats[s0+arm].update(sent=1,rescue=int(u==1),harm=int(u==-1),net=u,
                                             physical=int(physical(b,z)))
                for arm, prob in block['seal']['forecast'].items():
                    pr = prob[ix]
                    choose = picks[arm][ix]
                    stats[tier+'/cal/'+arm].update(n=1,
                        brier=sum((p0-int(j==u+1))**2 for j,p0 in enumerate(pr)),
                        expected_rescue=pr[2] if choose else 0.,expected_harm=pr[0] if choose else 0.,
                        rescue=int(choose and u==1),harm=int(choose and u==-1),sent=int(choose),
                        missed=int(not choose and u==1),nll=-math.log(max(pr[u+1],1e-30)))
                L, X = picks['L'+str(FINAL)][ix], picks['X'+str(FINAL)][ix]
                for desc,ok in [('only_L_rescues',u==1 and L and not X),('only_L_harms',u==-1 and L and not X),
                                ('L_prevents_X_harm',u==-1 and not L and X),('L_misses_X_rescue',u==1 and not L and X)]:
                    key = OPP[c]+'/'+desc
                    if ok and key not in examples:
                        examples[key]=dict(r=r,tier=tier,t=t,g=g,start=block['op'][j],arrived=a['obs'][q],
                            feedback=a['receipt'][q],common=alt,base=b['z'],new=z['z'],effect=u,
                            pX=block['seal']['forecast']['X'+str(FINAL)][ix],pL=block['seal']['forecast']['L'+str(FINAL)][ix])
            compares = [('L'+str(FINAL),q) for q in ('S','O','K','P','H'+str(FINAL),'X'+str(FINAL),'Hmatch','Xmatch','R')]
            compares += [('L12',a) for a in ('H12','X12','R12')]+[('retained',a) for a in ('K','S')]
            for left,right in compares:
                u = vals[left]-vals[right]
                stats[tier+'/pair/'+left+'-'+right].update(n=1,better=int(u>0),worse=int(u<0),net=u,
                    changed=int(cols[left]!=cols[right]),
                    both=int(f[cols[left]]['z']==3)-int(f[cols[right]]['z']==3))
        block = None
        return label

    label = [0,0,0]
    with gzip.open(R/f'{i}.jsonl.gz','rt',encoding='utf-8') as f:
        for line in f:
            row = json.loads(line)
            e = row['ev']
            if e=='origin':
                assert origin is None
                origin = row
            elif e=='open':
                close()
                ph,ids = row['ph'],row['ids']
                assert not ph.startswith('held') or kept is not None
                assert len(set(ids))==len(ids) and not (set(ids)&seen)
                seen.update(ids)
                wanted = [r for k,r in enumerate(ids) if ph!='practice' or row['slot'][k]==1 or
                          (row['slot'][k]==0 and row['planned'][k]<0)]
                assert all(t in (-1,0,1) for t in row['slot'])
                block = dict(row,index={r:j for j,r in enumerate(ids)},paths=defaultdict(dict),wanted=wanted)
                label = [0,0,0]
                phase_count[ph+'_open'] += len(ids)
            elif e=='arrive':
                assert block['ph']==row['ph'] and block['wanted']==row['ids'] and not block['paths']
                block['arrival']=row
                block['reached']={r:j for j,r in enumerate(row['ids'])}
                phase_count[row['ph']+'_reached'] += len(row['ids'])
                phase_count[row['ph']+'_eligible'] += sum(c>=0 for c in row['cohort'])
            elif e=='seal':
                assert block['ph']==row['ph'] and not block['paths']
                block['selection'] = check_seal(row,block['arrival'],row['ph'].startswith('held'))
                block['seal'] = row
            elif e=='path':
                ph,r = row['ph'],row['r']
                assert block['ph']==ph and (ph=='practice' or 'seal' in block)
                a,j,q = block['arrival'],block['index'][r],block['reached'][r]
                out = block['paths'][r]
                key = check_path(row,block['op'][j],a['obs'][q],out)
                assert key not in out and (key is None)==(not out)
                out[key]=row
                stats['cost/'+ph].update(episodes=1,steps=len(row['tr']))
            elif e=='fit':
                assert block['ph']=='practice'
                effect_counts = close()
                assert row['effects']==effect_counts and row['bill']==bill and row['count']==phase_count['practice_open']
                assert set(row['loss'])==set(VIEWS) and all(math.isfinite(x) for x in row['loss'].values())
                fits.append(dict(count=row['count'],bill=row['bill'],effect=effect_counts,loss=row['loss']))
            elif e=='keep':
                close()
                assert dict(valid)==row['values']
                kept = max(KEEP,key=valid.get)
                assert kept==row['keep']
            elif e=='end':
                close()
                end=row
            else:
                raise ValueError(e)
    assert end['keep']==kept and end['bill']==bill and bill['episodes']==phase_count['practice_reached']+bill['paired']
    assert bill['paired']==phase_count['practice_eligible']
    assert {k:bill[k] for k in ('episodes','steps')}==stats['cost/practice']
    assert end['cost']==sum((Counter(x) for k,x in stats.items() if k.startswith('cost/')),Counter())
    for ph,(_,n) in C['banks'].items():
        if not ph.startswith('practice'):
            assert phase_count[ph+'_open']==phase_count[ph+'_reached']==3*n
    assert phase_count['practice_open']==FINAL==len(fits)*C['block']
    for tier,values in frames.items():
        for receipts in values.values():
            obs = sum(receipts.values(),Counter())
            n = sum(obs.values())
            full = sum(max(0,c[1]-c[-1]) for c in receipts.values())
            snap = max(0,obs[1]-obs[-1])
            stats[tier+'/receipt_keys'].update(keys=1,roots=n,repeat_roots=n if n>1 else 0,
                variable_receipt_roots=n if len(receipts)>1 else 0,
                mixed_signs_roots=n if obs[1] and obs[-1] else 0,
                empirical_best_snapshot=snap,empirical_best_receipt=full)
    return dict(i=i,world=origin['world'],keep=kept,valid=valid,bill=bill,cost=end['cost'],counts=phase_count,
                stats=stats,fits=fits,examples=examples)

def main():
    n = read(R/'exit.json')
    assert n['complete'] and n['done']==C['sources']
    for path,s in read(R/'start.json')['pins'].items():
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==s
    with ProcessPoolExecutor(max_workers=C['workers']) as p:
        rows = list(p.map(verify,C['sources']))
    assert n['cost']==sum((Counter(r['cost']) for r in rows),Counter())
    acc = defaultdict(Counter)
    for r in rows:
        for k,v in r['stats'].items():
            acc[k].update(v)
    fields = ('n','sent','physical','rescue','harm','net','both','timely','intact','vsS')
    arms = ('B','K','P','S','O',*(a+str(t) for t in C['stages'] for a in VIEWS),*MATCHED,'retained')
    with (E/'comparison.csv').open('x',encoding='utf-8-sig',newline='') as f:
        out=csv.writer(f)
        out.writerow(['tier','arm',*fields])
        for q in ('near','tight','combined'):
            tiers = ('near','tight') if q=='combined' else (q,)
            for arm in arms:
                v = {k:sum(acc[t+'/'+arm][k] for t in tiers) for k in fields}
                assert v['net']==v['rescue']-v['harm']
                assert v['vsS']==v['net']-sum(acc[t+'/S']['net'] for t in tiers)
                out.writerow([q,arm,*[v[k] for k in fields]])
    with (E/'results.json').open('x',encoding='utf-8') as f:
        json.dump(dict(native=n,sources=rows,pooled=acc),f,indent=2,ensure_ascii=False,allow_nan=False)
    print('verified',n['cost'],dict(sum((Counter(r['counts']) for r in rows),Counter())))

if __name__=='__main__':
    main()
