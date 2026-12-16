"""Ticket-by-ticket read-only analysis; raw environment outcomes, NumPy readout independent of torch."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import csv
import gzip
import hashlib
import json
import sys
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
E=Path(__file__).resolve().parent;ROOT=E.parents[2];R=E/'run1';V=E.parent/'practice_value_of_declines_v358'
sys.path.insert(0,str(V))
from analyze358 import independent_book,check_path,effect,play,read
C=read(E/'contract.json');ORDER=tuple(C['fixed_choice_order'])

def near(a,b):np.testing.assert_allclose(a,b,rtol=3e-5,atol=1.2e-6)
def lin(x,s,k):
    y=x@s[k+'.weight'].T
    return y+s[k+'.bias'] if k+'.bias' in s else y
def relations(x,z,u,e,s,k):
    key=np.tanh(lin(np.column_stack([x,u,e]),s,k+'.source'))
    query=np.tanh(lin(z,s,k+'.target'))
    return lin(key,s,k+'.quality').T+(query*s[k+'.inter.weight'][0])@key.T
def transfers(b,l):
    if not b.size:return b.copy()
    # Remove common row shift; absent terms carry zero weight.
    mask=np.abs(b)>0
    peak=np.where(mask,l,-np.inf).max(1,keepdims=True);peak[~np.isfinite(peak)]=0.
    v=np.abs(b)*np.exp(np.where(mask,l-peak,0.));total=v.sum(1,keepdims=True)
    return np.sign(b)*np.abs(b).sum(1,keepdims=True)*v/np.where(total,total,1)
def desc(row,bl,js,qq,pre,lev):
    ret=[]
    for j,(rid,l) in enumerate(zip(row['ids'],js)):
        h=bl['index'][rid];o,k0=bl['op'][h];aa=bl['arrival'];v,k1=aa['obs'][l]
        ret.append(np.r_[np.tanh(np.array(o[1:8])/4.),np.eye(4)[k0],np.eye(4)[k1],
            np.tanh(np.array(v[1:8])/4.),np.eye(4)[v[8]],np.eye(2)[bl['goal'][h]-1],
            np.eye(2)[aa['cohort'][l]],np.eye(4)[row['offer'][j]],qq[j,0],qq[j,2],pre[j],lev[j]])
    return np.array(ret,dtype='f').reshape(-1,38).astype('d')

def verify(i):
    s={k:v.numpy().astype('d') for k,v in torch.load(R/f'{i}_scope.pt',map_location='cpu',weights_only=True).items()}
    with np.load(E.parent/'panel_horizon_transfer_v358b'/'run1'/f'{i}_acquisition.npz') as f:acq=f['D4']
    seen=set();bl=None;bout=0;nextphase='buy';start=chosen=support=None
    costs=defaultdict(Counter);pol=defaultdict(Counter);pairs=defaultdict(Counter)
    diag=Counter();selection=Counter();examples={};mechanism=defaultdict(Counter);bouts=[];fit=read(R/f'{i}_fit.json')
    assert set(fit['sources'])==set(C['sources'])-{i} and fit['rows']==7*48
    def phase_seal(row):
        nonlocal start
        assert bl['ph']==row['ph']==nextphase and not bl['paths'] and row['bout']==bout and row['anchor']==C['origins'][bout]
        js,sel,off,phi,q,m0=independent_book(row,bl)
        if nextphase=='buy':
            if row['anchor']:
                with np.load(V/'run1'/f"{i}_{row['anchor']}.npz") as d:start=d['actionL'],d['actionL_inverse']
            else:start=np.zeros(69),np.eye(69)/C['action_ridge']
        theta,P=start;pre=m0+phi@theta
        lev=np.maximum(0,(phi*(phi@P)).sum(1))**.5
        dsc=desc(row,bl,js,q,pre,lev);near(row['pre'],pre)
        bl.update(sel=sel,js=js,off=off,phi=phi,m0=m0,pre=pre,d=dsc,row=row)
        if nextphase=='buy':
            rank=np.column_stack([phi,q[:,2],q[:,0],pre,pre-m0,lev,lev*pre])@acq
            near(rank,row['score'])
            groups=row['groups'];pp=row['paid'];ix=[v for g in groups for v in g]
            assert sorted(ix)==np.flatnonzero(pre<=0).tolist() and pp==[max(g,key=rank.__getitem__) for g in groups]
            for g in groups:
                assert 1<=len(g)<=4 and len({(bl['arrival']['cohort'][js[j]],bl['goal'][bl['index'][row['ids'][j]]]) for j in g})==1
            return
        assert row['retained']==(chosen if nextphase=='blind' else None)
        with np.load(R/f'{i}_{bout}_{nextphase}.npz') as d:
            px=support['phi'];x=support['x'];u=support['u'];e=support['e']
            assert np.array_equal(d['root'],row['ids']) and np.array_equal(d['support'],support['rids'])
            for k,arr in [('x',x),('z',dsc),('u',u),('e',e),('pre',pre),('phi',phi)]:near(d[k],arr)
            # Equivalent feature-space rather than support-space solve.
            ww=phi@np.linalg.solve(np.linalg.inv(P)+px.T@px,px.T)
            near(ww,d['b'])
            m={'Z':pre,'G':pre+ww@e}
            gain=np.logaddexp(0.,lin(np.tanh(lin(dsc,s,'gain.0')),s,'gain.2')[:,0])/np.log(2)
            near(gain,row['gain']);m['A']=pre+gain*(ww@e)
            mean=x.mean(0,keepdims=True) if len(x) else np.zeros((1,38))
            le=relations(x,mean,u,e,s,'E')
            lr=relations(x,dsc,u,e,s,'R')
            ls={'E':le,'R':lr,'N':-((dsc[:,None,:]-x[None,:,:])**2).sum(-1)/4.}
            for k,l in ls.items():
                weights=transfers(ww,l)
                near(abs(weights).sum(1),abs(ww).sum(1))
                if k in ('E','R'):near(d[k],weights)
                m[k]=pre+gain*(weights@e)
            if nextphase=='blind':
                dz=(d['R'].astype('d')-d['E'].astype('d'))*e[None,:]*gain[:,None]
                near(dz.sum(1),m['R']-m['E']);bl['relation_contributions']=dz
                unit=mechanism[str(row['anchor'])]
                unit.update(eligible=len(pre),gain_sum=float(gain.sum()),gain_under_half=int((gain<.5).sum()),
                    gain_over_one=int((gain>1.).sum()),broad_delta_abs=float(abs(m['G']-pre).sum()),
                    R_delta_abs=float(abs(m['R']-pre).sum()),R_minus_E_abs=float(abs(m['R']-m['E']).sum()))
            if nextphase=='blind' and len(dsc)>1 and len(x)>1:
                # Pairwise evidence ranking under genuine queried target, not RLS normalization artifact.
                ii,jj=np.triu_indices(len(x),1)
                diff=lr[:,ii]-lr[:,jj]
                flip=(diff.min(0)<-1e-5)&(diff.max(0)>1e-5)
                diag.update(ordered_pairs_tested=len(ii),R_pairs_reversed=int(flip.sum()),E_pairs_reversed=0,
                    bouts_with_R_reversal=int(flip.any()),bouts_with_pairs=1)
            for k,v in m.items():
                near(v,row['margins'][k])
                assert (np.array(row['margins'][k])>0).tolist()==row['send'][k]
            if nextphase=='blind':
                perm=row['perm'];assert sorted(perm)==list(range(len(js)))
                for co in (0,1):
                    for g in (1,2):
                        for old in (False,True):
                            ids=[z for z in perm if bl['arrival']['cohort'][js[z]]==co and
                                bl['goal'][bl['index'][row['ids'][z]]]==g and row['send']['Z'][z]==old]
                            n=sum(row['send']['R'][z] for z in ids)
                            for k in ('A','E','N','G'):
                                order=sorted(ids,key=row['margins'][k].__getitem__,reverse=True)
                                assert set(order[:n])=={z for z in ids if row['send'][k+'M'][z]}
    def harvest(row):
        book=bl['row'];idx=book['paid'];rids=[book['ids'][j] for j in idx];u=[]
        assert row['rids']==rids and row['bout']==bout and set(bl['paths'])==set(bl['wanted'])
        paid=set(rids);cost=Counter()
        for rid,ps in bl['paths'].items():
            j=bl['sel'].get(rid);assert set(ps)==({None,(1,book['offer'][j])} if rid in paid else {None})
        for j,rid in zip(idx,rids):
            ps=bl['paths'][rid];a=ps[1,book['offer'][j]];base=ps[None];g=bl['goal'][bl['index'][rid]]
            u.append(effect(base['z'],a['z'],g));cost.update(pairs=1,request_steps=len(a['tr']),base_steps=len(base['tr']))
        assert u==row['u'] and cost==row['bill'];diag.update(purchases=len(u),positive_paid=u.count(1),negative_paid=u.count(-1),neutral_paid=u.count(0))
        idx=np.array(idx,int);u=np.array(u)
        return dict(rids=rids,x=bl['d'][idx],phi=bl['phi'][idx],u=u,e=u-bl['pre'][idx])
    def rate(row):
        book=bl['row'];tot=Counter();ar=bl['arrival'];ph=bl['ph'];assert set(bl['paths'])==set(bl['wanted'])
        sends=book['send']
        arms=list(sends)+(['keep','R_or_A','R_or_E'] if ph=='blind' else [])
        bill=Counter();y={k:[] for k in ORDER}
        for j,rid in enumerate(ar['ids']):
            h=bl['index'][rid];t=bl['slot'][h];g=bl['goal'][h];si=bl['sel'].get(rid);p=bl['paths'][rid]
            S=None if t<0 else play(t,bl['planned'][h] if t==0 else ar['planned'][j])
            req=None if si is None else (1,book['offer'][si]);assert S is None or si is None
            assert set(p)=={None,req,S}
            bg=p[None]['z'];val=effect(bg,p[req]['z'],g)
            acts={k:(req if si is not None and sends[k][si] else S) for k in sends}
            if ph=='blind':
                acts.update(keep=acts[chosen['all']],R_or_A=acts[chosen['R_or_A']],R_or_E=acts[chosen['R_or_E']])
            us={k:(val if si is not None and move is not None else 0) for k,move in acts.items()}
            if si is not None:
                bill.update(panel_pairs=1,panel_alt_steps=len(p[req]['tr']))
                for k in ORDER:tot[k]+=us[k]
            for k in arms:
                move=acts[k];zz=p[move]['z']
                pol[f'{ph}/{book["anchor"]}/{k}'].update(tasks=1,eligible=int(si is not None),new=int(si is not None and move is not None),
                    saved=int(us[k]==1),harmed=int(us[k]==-1),net=us[k],vsZ=us[k]-us['Z'],
                    both=int(zz==3),timely=int(bool(zz&1)),intact=int(bool(zz&2)),executed_steps=len(p[move]['tr']))
                if si is not None and k in ORDER:y[k].append((book['margins'][k][si]-val)**2)
            if ph=='blind':
                for left,right in [('R',k) for k in ('E','A','N','G','Z','EM','AM','NM','GM')]+[('keep','Z'),('R_or_A','A'),('R_or_E','E')]:
                    a=us[left];c=us[right];p0=p[acts[left]]['z'];p1=p[acts[right]]['z']
                    pairs[f'{book["anchor"]}/{left}-{right}'].update(changed=int(acts[left]!=acts[right]),better=int(a>c),
                        worse=int(a<c),net=a-c,both=int(p0==3)-int(p1==3),saves=int(a==1)-int(c==1),harms=int(a==-1)-int(c==-1))
                    if left=='R' and right=='E' and a!=c:
                        name='helps' if a>c else 'hurts'
                        if name not in examples:
                            impact=bl['relation_contributions'][si];rank=np.argsort(-abs(impact))[:3]
                            examples[name]=dict(bout=bout,anchor=book['anchor'],world=i,root=rid,goal=g,
                                nominal=ar['nominal'][j],proposed=book['offer'][si],R_sent=bool(sends['R'][si]),
                                E_sent=bool(sends['E'][si]),R_margin=book['margins']['R'][si],E_margin=book['margins']['E'][si],
                                base=bg,attempt=p[req]['z'],observed_effect=val,number_paid=len(support['u']),
                                largest_contributions_R_minus_E=[dict(paid_root=int(support['rids'][q]),
                                    measured_effect=int(support['u'][q]),pre=float(support['u'][q]-support['e'][q]),
                                    margin_contribution=float(impact[q])) for q in rank])
        for k in ORDER:pol[f'{ph}/{book["anchor"]}/{k}']['squared_error_sum']+=sum(y[k])
        assert tot==row['sums'] and bill==row['bill'];return tot
    with gzip.open(R/f'{i}.jsonl.gz','rt',encoding='utf8') as f:
        for ln in f:
            row=json.loads(ln);ev=row['ev']
            if ev=='origin':assert row['i']==i
            elif ev=='open':
                ids=row['ids'];ph=row['ph'];assert bl is None and ph==nextphase and len(ids)==C[ph+'_per_bout']
                assert not set(ids)&seen and len(set(ids))==len(ids);seen.update(ids)
                wanted=[r for j,r in enumerate(ids) if ph!='buy' or row['slot'][j]==1 or (row['slot'][j]==0 and row['planned'][j]<0)]
                bl=dict(row,index={r:j for j,r in enumerate(ids)},wanted=wanted,paths=defaultdict(dict))
                costs[ph]['scheduled']+=len(ids)
            elif ev=='arrive':
                assert row['ids']==bl['wanted'] and not bl['paths']
                ar=row;bl.update(arrival=row,reached={r:j for j,r in enumerate(row['ids'])})
                for j,r in enumerate(ar['ids']):
                    h=bl['index'][r];t=bl['slot'][h]
                    assert ar['nominal'][j]==ar['obs'][j][1] and ar['cohort'][j]==(0 if t==0 and bl['planned'][h]<0 else 1 if t==1 and ar['planned'][j]<0 else -1)
            elif ev in ('buy_seal','app_seal'):phase_seal(row)
            elif ev=='path':
                rid=row['r'];assert row['ph']==bl['ph'] and 'row' in bl
                paths=bl['paths'][rid];key=check_path(row,bl['op'][bl['index'][rid]],bl['arrival']['obs'][bl['reached'][rid]],paths)
                assert key not in paths and (key is None)==(not paths)
                paths[key]=row;costs[bl['ph']].update(episodes=1,steps=len(row['tr']))
            elif ev=='support':
                assert nextphase=='buy';support=harvest(row);bl=None;nextphase='try'
            elif ev=='panel_end':
                assert row['ph']==nextphase and row['bout']==bout
                sc=rate(row);bl=None
                if nextphase=='try':nextphase='selection';try_sums=dict(sc)
                else:
                    bouts.append(dict(bout=bout,anchor=C['origins'][bout],tryout=try_sums,selected=chosen,blind=dict(sc)))
                    nextphase='buy';bout+=1;chosen=None
            elif ev=='retain':
                assert nextphase=='selection' and row['bout']==bout
                chosen={k:max(a,key=lambda z:sc[z]) for k,a in [('all',ORDER),('R_or_A',('A','R')),('R_or_E',('E','R'))]}
                assert chosen==row['chosen'] and sc==row['try_scores'];nextphase='blind'
                selection.update(k+'/'+a for k,a in chosen.items())
            elif ev=='end':
                assert bout==len(C['origins']) and bl is None and nextphase=='buy'
                assert row['cost']=={k:sum(v[k] for v in costs.values()) for k in ('episodes','steps')}
            else:raise ValueError(ev)
    return dict(i=i,diagnosis=diag,policies=pol,pairs=pairs,cost=costs,selection=selection,examples=examples,mechanism=mechanism,bouts=bouts)

def main():
    n=read(R/'exit.json');assert n['complete']
    for p,h in read(R/'start.json')['pins'].items():assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h
    with ProcessPoolExecutor(max_workers=8) as pool:rows=list(pool.map(verify,C['sources']))
    p=defaultdict(Counter);pairs=defaultdict(Counter);cost=defaultdict(Counter);selection=Counter();diag=Counter();mech=defaultdict(Counter)
    for r in rows:
        diag.update(r['diagnosis']);selection.update(r['selection'])
        for k,v in r['policies'].items():
            ph,anchor,a=k.split('/');p[k].update(v);p[ph+'/all/'+a].update(v)
        for k,v in r['pairs'].items():
            anchor,a=k.split('/');pairs[k].update(v);pairs['all/'+a].update(v)
        for k,v in r['cost'].items():cost[k].update(v)
        for k,v in r['mechanism'].items():mech[k].update(v);mech['all'].update(v)
    assert n['cost']=={k:sum(v[k] for v in cost.values()) for k in ('episodes','steps')}
    archive=sum((Counter({k:v for k,v in read(R/f'{i}_archive.json').items() if k!='source'}) for i in C['sources']),Counter())
    out=dict(native=n,archive=archive,pooled=dict(policies=p,pairs=pairs,diagnosis=diag,selection=selection,cost=cost,mechanism=mech),sources=rows)
    with (E/'results.json').open('x',encoding='utf8') as f:json.dump(out,f,indent=2,allow_nan=False,ensure_ascii=False)
    with (E/'comparison.csv').open('x',encoding='utf-8-sig',newline='') as f:
        cols=('tasks','eligible','new','saved','harmed','net','vsZ','both','timely','intact','executed_steps','mse_eligible')
        w=csv.writer(f);w.writerow(('phase','anchor','strategy',*cols))
        for group,entry in p.items():
            k=group.split('/');mse=entry['squared_error_sum']/entry['eligible'] if 'squared_error_sum' in entry else ''
            w.writerow([*k,*(entry[c] for c in cols[:-1]),mse])
    print('verified',n['cost'],dict(diag),dict(selection))
if __name__=='__main__':main()
