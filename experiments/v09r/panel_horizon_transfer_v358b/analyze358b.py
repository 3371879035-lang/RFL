"""Cross-check both the matched retrospective fits and every new paired practice/application."""
import csv
import gzip
import hashlib
import json
import os
import sys
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import numpy as np
E=Path(__file__).resolve().parent
ROOT=E.parents[2];R=E/'run1'
V=E.parent/'practice_value_of_declines_v358'
sys.path[:0]=[str(V),str(ROOT/'src')]
from analyze358 import Fit,check_path,close_enough,effect,independent_book,physical,play,read
from rfl_practice_value_of_declines_v358 import unpack
C=read(E/'contract.json')
AR=('S1','D4','H','U')
POL=('S','Z',*AR,'S1M','HM','UM','ZM')

def psi(x,q,m0,b,inv):
    m=m0+x@b
    lev=np.sqrt(np.maximum((x*(x@inv)).sum(1),0.))
    return np.column_stack((x,q[:,2],q[:,0],m,m-m0,lev,lev*m))

def history(i):
    action=Fit(69,C['action_ridge'])
    meta={a:Fit(75,C['meta_ridge']) for a in ('S1','D4')}
    hist=read(R/f'{i}_history.json');records=hist['records']
    t=0
    with gzip.open(V/'run1'/f'{i}.jsonl.gz','rt',encoding='utf8') as f:
        for ln in f:
            row=json.loads(ln);ev=row['ev']
            if ev=='open':
                if row['ph']!='practice':break
                goals=dict(zip(row['ids'],row['goal']))
            elif ev=='practice_seal':
                book=row
                roots=row['ids'];ri={r:j for j,r in enumerate(roots)}
                phi=unpack(row['phi'],len(roots));q=np.array(row['q0']);m0=q[:,2]-q[:,0]
                js=np.array([r0['take']['L'] for r0 in row['plan']],int)
                probes=np.array(row['probes'],int)
                asked=set(roots[j] for j in np.r_[js,probes]);base={};result={}
            elif ev=='path' and row['r'] in asked:
                r=row['r'];j=ri[r]
                if row['slot'] is None:base[r]=row['z']
                elif row['slot']==[1,book['offer'][j]]:result[j]=effect(base[r],row['z'],goals[r])
            elif ev=='learn':
                j0=t%4;rr=records[t//4]
                if j0==0:
                    w=action.coef();inv=action.inv();ww=[w.copy()]
                    features=psi(phi,q,m0,w,inv)[js]
                    weights=np.array([r['weight']['L'] for r in book['plan']])
                    assert rr['ids']==[roots[j] for j in js]
                    for j in js:
                        v=inv@phi[j];gain=v/(1+v@phi[j])
                        w+=gain*(result[j]-m0[j]-w@phi[j]);inv-=np.outer(gain,v)
                        ww.append(w.copy())
                    nsum=0
                y=np.array([result[j] for j in probes],int)
                decisions=np.array(ww)@phi[probes].T + m0[probes][None,:]>0
                c=np.diff(decisions.astype('i8'),axis=0)@y;nsum+=len(y)
                if j0==0:
                    assert c.tolist()==row['credit']['L']==rr['short'] and rr['ns']==len(y)
                    total=c.copy()
                else:total+=c
                if j0==3:
                    assert total.tolist()==rr['combined'] and nsum==rr['N']
                    for k,lab,n in [('S1',rr['short'],rr['ns']),('D4',rr['combined'],rr['N'])]:
                        meta[k].add(features,np.array(lab)*100./n,weights)
                both=np.r_[js,probes];obs=np.array([result[j] for j in both])
                action.add(phi[both],obs-m0[both]);t+=1
    assert t==48 and len(records)==12
    with np.load(R/f'{i}_acquisition.npz') as saved:
        for k,m in meta.items():close_enough(m.coef(),saved[k])
    return {k:m.coef() for k,m in meta.items()}

def verify(i):
    acq=history(i)
    pstat=defaultdict(Counter);pair=defaultdict(Counter);scope=defaultdict(Counter);cost=defaultdict(Counter)
    bill={k:Counter() for k in ('B',*AR)}
    buying=Counter();seen=set();n_bouts=0;bl=orig=end=None
    def precheck(row,ph):
        js,sel,a,x,q,m0=independent_book(row,bl)
        bl.update(sel=sel,a=a,x=x,q=q,m0=m0,row=row)
        tier=bl['anchor']
        if ph=='buy':
            inv=np.eye(69)/C['action_ridge'];w=np.zeros(69)
            if tier:
                with np.load(V/'run1'/f'{i}_{tier}.npz') as d:
                    inv=d['actionL_inverse'];w=d['actionL']
            m=m0+x@w
            close_enough(row['baseline'],m)
            xx=psi(x,q,m0,w,inv)
            for k,h in acq.items():close_enough(row['scores'][k],xx@h)
            bl.update(w=w,inv=inv)
            seen0=[]
            for r in row['plan']:
                g=r['group'];assert 1<=len(g)<=4 and len(set(g))==len(g)
                seen0+=g
                assert len({(bl['arrival']['cohort'][js[j]],bl['goal'][bl['index'][row['ids'][j]]]) for j in g})==1
                for a0 in ('S1','D4'):assert r['take'][a0]==max(g,key=row['scores'][a0].__getitem__)
                assert r['take']['H']==max(g,key=row['baseline'].__getitem__) and r['take']['U'] in g
                buying.update(groups=1,choice=int(len(g)>1),D4_diff_S1=int(r['take']['D4']!=r['take']['S1']),
                    D4_diff_H=int(r['take']['D4']!=r['take']['H']),D4_diff_U=int(r['take']['D4']!=r['take']['U']),
                    unique=len(set(r['take'].values())))
            assert sorted(seen0)==[j for j,v in enumerate(row['baseline']) if v<=0]
        else:
            for k,w in learned.items():
                close_enough(m0+x@w,row['margins'][k])
                assert (np.array(row['margins'][k])>0.).tolist()==row['chosen'][k]
            assert sorted(row['perm'])==list(range(len(js)))
            for co in (0,1):
                for g in (1,2):
                    for initial in (True,False):
                        ix=[j for j in row['perm'] if bl['arrival']['cohort'][js[j]]==co and
                            bl['goal'][bl['index'][row['ids'][j]]]==g and row['chosen']['Z'][j]==initial]
                        count=sum(row['chosen']['D4'][j] for j in ix)
                        for m in ('S1','U','H','Z'):
                            order=sorted(ix,key=row['margins'][m].__getitem__,reverse=True)
                            assert set(order[:count])=={j for j in ix if row['chosen'][m+'M'][j]}
    def get_weights():
        row=bl['row'];all_paths=bl['paths'];x=bl['x'];m0=bl['m0'];inv=bl['inv'];start=bl['w']
        assert set(all_paths)==set(bl['wanted'])
        selected={row['ids'][j] for g in row['plan'] for j in g['take'].values()}
        for r,paths in all_paths.items():
            base=paths[None]
            bill['B'].update(episodes=1,steps=len(base['tr']))
            assert set(paths)==({None,(1,row['offer'][bl['sel'][r]])} if r in selected else {None})
        out={'Z':start}
        for a in AR:
            js=np.array([r['take'][a] for r in row['plan']],int)
            y=[]
            for j in js:
                rid=row['ids'][j];p=all_paths[rid];k=(1,row['offer'][j])
                y.append(effect(p[None]['z'],p[k]['z'],bl['goal'][bl['index'][rid]]))
                bill[a].update(episodes=1,steps=len(p[k]['tr']))
            # Batch solution for a continuation from the recorded prior precision and weights.
            precision=np.linalg.inv(inv);z=x[js]
            out[a]=np.linalg.solve(precision+z.T@z,precision@start+z.T@(np.array(y)-m0[js]))
        return out
    def app():
        row,ar=bl['row'],bl['arrival']
        assert set(bl['paths'])==set(ar['ids'])
        anchor=bl['anchor']
        for j,r in enumerate(ar['ids']):
            idx=bl['index'][r];t=bl['slot'][idx];g=bl['goal'][idx];si=bl['sel'].get(r)
            S=None if t<0 else play(t,bl['planned'][idx] if t==0 else ar['planned'][j])
            assert S is None or si is None
            req=(1,row['offer'][si]) if si is not None else None
            p=bl['paths'][r];bg=p[None]
            assert set(p)=={None,req,S}
            use={'S':S}
            for k,v in row['chosen'].items():use[k]=req if si is not None and v[si] else S
            u={k:effect(bg['z'],p[move]['z'],g) for k,move in use.items()}
            yy=effect(bg['z'],p[req]['z'],g)
            if si is not None:
                scope[str(anchor)].update(eligible=1,old_refuse=int(use['Z'] is None),offer_safe=int(yy==1),offer_harm=int(yy==-1))
            for k,move in use.items():
                q=p[move]
                pstat[str(anchor)+'/'+k].update(n=1,sent=int(move is not None),true_path=int(physical(bg,q)),
                    vsS=u[k]-u['S'],vsZ=u[k]-u['Z'],rescued=int(si is not None and u[k]==1),
                    harmed=int(si is not None and u[k]==-1),new=int(si is not None and move is not None),
                    regained=int(si is not None and use['Z'] is None and u[k]==1),
                    added_harm=int(si is not None and use['Z'] is None and u[k]==-1),
                    lost=int(si is not None and move is None and u['Z']==1),
                    avoided=int(si is not None and move is None and u['Z']==-1),
                    both=int(q['z']==3),timely=int(bool(q['z']&1)),intact=int(bool(q['z']&2)))
            for right in ('S1','U','H','S1M','UM','HM','Z'):
                pair[str(anchor)+'/'+right].update(diff=int(use['D4']!=use[right]),better=int(u['D4']>u[right]),
                    worse=int(u['D4']<u[right]),net=u['D4']-u[right],
                    both=int(p[use['D4']]['z']==3)-int(p[use[right]]['z']==3))
    with gzip.open(R/f'{i}.jsonl.gz','rt',encoding='utf8') as f:
        for ln in f:
            row=json.loads(ln);e=row['ev']
            if e=='origin':orig=row
            elif e=='open':
                assert bl is None
                ph,ids=row['ph'],row['ids'];assert not row['panel'] and not set(ids)&seen and len(set(ids))==len(ids)
                seen.update(ids)
                assert len(ids)==C['buy_per_bout' if ph=='buy' else 'application_per_bout']
                wanted=[r for j,r in enumerate(ids) if ph=='application' or row['slot'][j]==1 or (row['slot'][j]==0 and row['planned'][j]<0)]
                bl=dict(row,index={r:j for j,r in enumerate(ids)},wanted=wanted,paths=defaultdict(dict))
                cost[ph]['open']+=len(ids)
            elif e=='arrive':
                assert row['ids']==bl['wanted'] and bl['ph']==row['ph'] and not bl['paths']
                bl.update(arrival=row,reached={r:j for j,r in enumerate(row['ids'])})
                for j,r in enumerate(row['ids']):
                    z=bl['index'][r];t=bl['slot'][z]
                    assert row['nominal'][j]==row['obs'][j][1] and bl['goal'][z] in (1,2)
                    assert row['cohort'][j]==(0 if t==0 and bl['planned'][z]<0 else 1 if t==1 and row['planned'][j]<0 else -1)
            elif e in ('buy_seal','app_seal'):
                assert not bl['paths'] and row['bout']==n_bouts and row['anchor']==C['origins'][n_bouts]
                bl['anchor']=row['anchor']
                assert row['ph']==bl['ph'] and (e=='buy_seal')==(row['ph']=='buy')
                precheck(row,row['ph'])
            elif e=='path':
                ph,r=row['ph'],row['r']
                assert ph==bl['ph'] and 'row' in bl
                v=bl['paths'][r]
                k=check_path(row,bl['op'][bl['index'][r]],bl['arrival']['obs'][bl['reached'][r]],v)
                assert k not in v and (k is None)==(not v)
                v[k]=row;cost[ph].update(episodes=1,steps=len(row['tr']))
            elif e=='learn':
                assert bl['ph']=='buy' and row['bout']==n_bouts
                learned=get_weights();assert bill==row['bill'];bl=None
            elif e=='bout_end':
                assert bl['ph']=='application' and row['bout']==n_bouts
                app();n_bouts+=1;bl=None
            elif e=='end':end=row
            else:raise ValueError(e)
    assert n_bouts==len(C['origins']) and end['cost']=={k:sum(v[k] for v in cost.values()) for k in ('episodes','steps')}
    assert end['bill']==bill and all(bill[k]['episodes']==buying['groups'] for k in AR)
    assert cost['buy']['episodes']==bill['B']['episodes']+buying['unique']
    return dict(i=i,world=orig['world'],hist=orig['history'],buying=buying,phase=cost,cost=end['cost'],
                bill=bill,scope=scope,policy=pstat,comparison=pair)

def main():
    n=read(R/'exit.json');assert n['complete'] and n['done']==C['sources']
    for p,h in read(R/'start.json')['pins'].items():assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h
    with ProcessPoolExecutor(max_workers=C['workers']) as pool:rows=list(pool.map(verify,C['sources']))
    assert n['cost']==sum((Counter(r['cost']) for r in rows),Counter())
    data={}
    for key in ('buying','hist'):
        data[key]=sum((Counter(z[key]) for z in rows),Counter())
    for key in ('phase','scope','bill','policy','comparison'):
        s=data[key]=defaultdict(Counter)
        for z in rows:
            for a,el in z[key].items():s[a].update(el)
    for key,arms in [('policy',POL),('comparison',('S1','U','H','S1M','UM','HM','Z'))]:
        st=data[key]
        for a in arms:
            for t in sorted(set(C['origins'])):st['all/'+a].update(st[str(t)+'/'+a])
    with (E/'comparison.csv').open('x',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f);cols=('n','new','rescued','harmed','vsS','vsZ','regained','added_harm','lost','avoided','both','timely','intact')
        w.writerow(['anchor','arm',*cols])
        for t in [*sorted(set(C['origins'])),'all']:
            for a in POL:
                z=data['policy'][str(t)+'/'+a]
                assert z['vsS']==z['rescued']-z['harmed'] and z['vsZ']==z['regained']-z['added_harm']+z['avoided']-z['lost']
                w.writerow([t,a,*(z[k] for k in cols)])
    with (E/'results.json').open('x',encoding='utf8') as f:
        json.dump(dict(native=n,pooled=data,sources=rows),f,indent=2,ensure_ascii=False,allow_nan=False)
    print('Verified',n['cost'],data['buying'],data['hist'])

if __name__=='__main__':main()
