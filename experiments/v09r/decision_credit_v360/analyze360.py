"""Reconstruct historical action-credit fits and audit whole-policy choices from native paths."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import csv,gzip,json,hashlib,sys
from pathlib import Path
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
E=Path(__file__).resolve().parent;ROOT=E.parents[2];R=E/'run1';V=E.parent/'experience_scope_v359'
sys.path.insert(0,str(V))
from analyze359 import read,np,torch,desc,lin,relations,transfers,near,independent_book,check_path,effect,play
C=read(E/'contract.json');ORDER=tuple(C['order'])
def alternatives(s,x,z,pre,b,u,e):
    lr=relations(x,z,u,e,s,'R');w=transfers(b,lr);m=w@e
    g=np.logaddexp(0.,lin(np.tanh(lin(z,s,'gain.0')),s,'gain.2')[:,0])/np.log(2.)
    return pre+g*m,pre+m
def features(z,pre,f):
    return np.column_stack((np.ones(len(z)),z,f,f-pre,pre>0,f>0,z*np.sign(f-pre)[:,None]))
def historical(i,s,official):
    rows=[]
    with np.load(V/'run1'/f'{i}_archive.npz') as old:
        for j in range(48):
            z,pre,b,u,e,x,y=[old[f'{j}_{k}'].astype('d') for k in ('z','pre','b','u','e','x','y')]
            _,f=alternatives(s,x,z,pre,b,u,e);di=(f>0).astype(int)-(pre>0).astype(int)
            rows.append((features(z,pre,f),di,y))
    x,di,y=[np.concatenate(col) for col in zip(*rows)]
    # Training code accumulated per batch; here use a single design matrix.
    for k,ix in [('Y',np.ones(len(y),bool)),('H',di!=0)]:
        a=x[ix];result=np.linalg.solve(C['gate_ridge']*np.eye(a.shape[1])+a.T@a,a.T@y[ix])
        near(result,official[k])
    near(official['D'],[y[di==j].sum()/((di==j).sum()+C['gate_ridge']) for j in (-1,1)])
    old=read(R/f'{i}_fit.json')
    assert (old['targets'],old['disagree'],old['better'],old['worse'],old['neutral'])==(len(y),int((di!=0).sum()),int((di*y>0).sum()),int((di*y<0).sum()),int(((di!=0)&(y==0)).sum()))
    return {k:old[k] for k in ('targets','disagree','better','worse','neutral','turn_on','turn_off')}
def verify(i):
    s={k:v.numpy().astype('d') for k,v in torch.load(V/'run1'/f'{i}_scope.pt',map_location='cpu',weights_only=True).items()}
    with np.load(R/f'{i}_gates.npz') as f:gates={k:f[k] for k in f}
    hist=historical(i,s,gates)
    with np.load(E.parent/'panel_horizon_transfer_v358b'/'run1'/f'{i}_acquisition.npz') as f:acq=f['D4']
    bl=None;seen=set();b=0;phase='buy';selected=None;supp=None
    costs=defaultdict(Counter);policy=defaultdict(Counter);pair=defaultdict(Counter);credit=defaultdict(Counter)
    sels=Counter();diag=Counter();examples={};bouts=[]
    def opened(row):
        ids=row['ids'];assert len(ids)==C[phase+'_per_bout'] and row['ph']==phase and not seen&set(ids) and len(set(ids))==len(ids)
        seen.update(ids);wanted=[r for j,r in enumerate(ids) if phase!='buy' or row['slot'][j]==1 or (row['slot'][j]==0 and row['planned'][j]<0)]
        costs[phase]['scheduled']+=len(ids)
        return dict(row,index={r:j for j,r in enumerate(ids)},wanted=wanted,paths=defaultdict(dict))
    def sealed(row):
        nonlocal theta,P
        assert phase==row['ph'] and b==row['bout'] and not bl['paths'] and C['origins'][b]==row['anchor']
        js,sel,off,phi,q,m0=independent_book(row,bl)
        if phase=='buy':
            t=C['origins'][b]
            if t:
                with np.load(E.parent/'practice_value_of_declines_v358'/'run1'/f'{i}_{t}.npz') as d:theta,P=d['actionL'],d['actionL_inverse']
            else:theta,P=np.zeros(69),np.eye(69)/3.
        pre=m0+phi@theta;lev=np.maximum(0.,(phi*(phi@P)).sum(1))**.5
        d=desc(row,bl,js,q,pre,lev);near(pre,row['pre'])
        bl.update(js=js,sel=sel,row=row,phi=phi,d=d,pre=pre)
        if phase=='buy':
            rank=np.column_stack([phi,q[:,2],q[:,0],pre,pre-m0,lev,lev*pre])@acq;near(rank,row['score'])
            groups=row['groups'];assert sorted(j for gr in groups for j in gr)==np.flatnonzero(pre<=0).tolist()
            for gr in groups:
                assert 1<=len(gr)<=4 and len({(bl['arrival']['cohort'][js[j]],bl['goal'][bl['index'][row['ids'][j]]]) for j in gr})==1
            assert row['paid']==[max(gr,key=rank.__getitem__) for gr in groups];return
        assert row['retained']==(selected if phase=='blind' else None)
        px,x,u,e=supp
        w=phi@np.linalg.solve(np.linalg.inv(P)+px.T@px,px.T);small,full=alternatives(s,x,d,pre,w,u,e)
        # For ties audit the actual float-precision sealed F and verify its margins independently.
        for k,vec in [('Z',pre),('S',small),('F',full)]:
            near(row['margins'][k],vec);assert row['send'][k]==(np.array(row['margins'][k])>0).tolist()
        full=np.array(row['margins']['F']);di=(full>0).astype(int)-(pre>0).astype(int)
        assert di.tolist()==row['direction'];design=features(d,pre,full)
        for k in ('D','Y','H'):
            yhat=np.where(di>0,gates[k][1],gates[k][0]) if k=='D' else design@gates[k]
            near(yhat,row['v'][k])
            assert np.where(di*np.array(row['v'][k])>0,full>0,pre>0).tolist()==row['send'][k]
        if phase=='blind':
            perm=row['perm'];assert sorted(perm)==list(range(len(js)))
            for co in (0,1):
                for g in (1,2):
                    for prv in (False,True):
                        ix=[j for j in perm if bl['arrival']['cohort'][js[j]]==co and bl['goal'][bl['index'][row['ids'][j]]]==g and row['send']['Z'][j]==prv]
                        n=sum(row['send']['H'][j] for j in ix)
                        for k in ('D','Y','S','F','Z'):
                            order=sorted(ix,key=row['margins'][k].__getitem__,reverse=True)
                            assert set(order[:n])=={j for j in ix if row['send'][k+'M'][j]}
    def support(row):
        book=bl['row'];pp=book['paid'];rids=[book['ids'][j] for j in pp];u=[];paid=set(rids);bill=Counter()
        assert set(bl['paths'])==set(bl['wanted']) and row['rids']==rids
        for rid,paths in bl['paths'].items():
            assert set(paths)==({None,(1,book['offer'][bl['sel'][rid]])} if rid in paid else {None})
        for j,rid in zip(pp,rids):
            paths=bl['paths'][rid];bg=paths[None];act=paths[1,book['offer'][j]]
            u.append(effect(bg['z'],act['z'],bl['goal'][bl['index'][rid]]))
            bill.update(pairs=1,base_steps=len(bg['tr']),request_steps=len(act['tr']))
        assert u==row['u'] and bill==row['bill']
        diag.update(purchases=len(u),positive=u.count(1),negative=u.count(-1),neutral=u.count(0))
        pp=np.asarray(pp,int);u=np.array(u)
        return bl['phi'][pp],bl['d'][pp],u,u-bl['pre'][pp]
    def rate(row):
        book=bl['row'];ar=bl['arrival'];tot=Counter();bill=Counter();assert set(ar['ids'])==set(bl['paths'])
        t=C['origins'][b]
        for j,rid in enumerate(ar['ids']):
            pos=bl['index'][rid];g=bl['goal'][pos];tt=bl['slot'][pos];ix=bl['sel'].get(rid);ps=bl['paths'][rid]
            S=None if tt<0 else play(tt,bl['planned'][pos] if tt==0 else ar['planned'][j])
            req=None if ix is None else (1,book['offer'][ix]);assert S is None or ix is None
            assert set(ps)=={None,req,S}
            y=effect(ps[None]['z'],ps[req]['z'],g);uses={k:(req if ix is not None and v[ix] else S) for k,v in book['send'].items()}
            if phase=='blind':uses.update(keep=uses[selected['all']],H_or_Z=uses[selected['H_or_Z']])
            u={k:(y if ix is not None and action is not None else 0) for k,action in uses.items()}
            if ix is not None:
                for k in ORDER:tot[k]+=u[k]
                bill.update(panel_pairs=1,panel_alt_steps=len(ps[req]['tr']))
                di=book['direction'][ix]
                if di!=0:
                    adv=di*y
                    for k in ('D','Y','H','F','Z'):
                        switch=uses[k]!=uses['Z'];v=credit[f'{phase}/{t}/{k}']
                        v.update(potential=1,profitable=int(adv>0),costly=int(adv<0),neutral=int(adv==0),
                            try_switch=int(switch),kept_good=int(switch and adv>0),kept_bad=int(switch and adv<0),
                            kept_neutral=int(switch and adv==0),missed_good=int(not switch and adv>0),avoided_bad=int(not switch and adv<0))
            for k,action in uses.items():
                z=ps[action]['z']
                policy[f'{phase}/{t}/{k}'].update(tasks=1,eligible=int(ix is not None),new=int(ix is not None and action is not None),
                    saved=int(u[k]>0),harmed=int(u[k]<0),vsZ=u[k]-u['Z'],both=int(z==3),timely=int(bool(z&1)),
                    intact=int(bool(z&2)),executed_steps=len(ps[action]['tr']))
            if phase=='blind':
                for left,right in [('H',k) for k in ('Z','F','D','Y','S','DM','YM','FM','SM','ZM')]+[('keep','Z'),('H_or_Z','Z')]:
                    a=u[left];v=u[right];pair[f'{t}/{left}-{right}'].update(changed=int(uses[left]!=uses[right]),better=int(a>v),
                        worse=int(a<v),net=a-v,both=int(ps[uses[left]]['z']==3)-int(ps[uses[right]]['z']==3))
                if u['H']!=u['Y']:
                    name='helps' if u['H']>u['Y'] else 'hurts'
                    if name not in examples:examples[name]=dict(b=b,root=rid,g=g,base=ps[None]['z'],alternative=ps[req]['z'],
                        proposed=req[1],incumbent=book['send']['Z'][ix],value_all=book['v']['Y'][ix],value_credit=book['v']['H'][ix],
                        Y_send=book['send']['Y'][ix],H_send=book['send']['H'][ix])
        assert tot==row['sums'] and bill==row['bill'];return dict(tot)
    theta=P=None
    with gzip.open(R/f'{i}.jsonl.gz','rt',encoding='utf8') as f:
        for l in f:
            row=json.loads(l);ev=row['ev']
            if ev=='origin':assert row['i']==i
            elif ev=='open':assert bl is None;bl=opened(row)
            elif ev=='arrive':
                assert row['ids']==bl['wanted'] and not bl['paths']
                bl.update(arrival=row,reached={r:j for j,r in enumerate(row['ids'])})
                for j,rid in enumerate(row['ids']):
                    h=bl['index'][rid];t=bl['slot'][h]
                    assert row['nominal'][j]==row['obs'][j][1] and row['cohort'][j]==(0 if t==0 and bl['planned'][h]<0 else 1 if t==1 and row['planned'][j]<0 else -1)
            elif ev in ('app_seal','buy_seal'):sealed(row)
            elif ev=='path':
                assert 'row' in bl and phase==row['ph'];rid=row['r'];v=bl['paths'][rid]
                key=check_path(row,bl['op'][bl['index'][rid]],bl['arrival']['obs'][bl['reached'][rid]],v)
                assert key not in v and (key is None)==(not v)
                v[key]=row;costs[phase].update(episodes=1,steps=len(row['tr']))
            elif ev=='support':
                assert phase=='buy';supp=support(row);phase='try';bl=None
            elif ev=='panel_end':
                assert phase==row['ph'] and row['bout']==b;sc=rate(row);bl=None
                if phase=='try':try_sc=sc;phase='pick'
                else:
                    bouts.append(dict(b=b,anchor=C['origins'][b],try_scores=try_sc,blind=sc,selection=selected))
                    b+=1;phase='buy';selected=None
            elif ev=='retain':
                assert phase=='pick' and row['bout']==b and try_sc==row['try_scores']
                selected={k:max(a,key=lambda z:try_sc.get(z,0)) for k,a in [('all',ORDER),('H_or_Z',('Z','H'))]}
                assert selected==row['chosen'];sels.update(k+'/'+a for k,a in selected.items());phase='blind'
            elif ev=='end':
                assert b==len(C['origins']) and phase=='buy' and bl is None
                assert row['cost']=={k:sum(v[k] for v in costs.values()) for k in ('episodes','steps')}
            else:raise ValueError(ev)
    return dict(i=i,hist=hist,diag=diag,pol=policy,pair=pair,credit=credit,cost=costs,selection=sels,bouts=bouts,examples=examples)
def main():
    n=read(R/'exit.json');assert n['complete']
    for p,h in read(R/'start.json')['pins'].items():assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h
    with ProcessPoolExecutor(max_workers=8) as pool:rows=list(pool.map(verify,C['sources']))
    out={}
    for key in ('cost','pol','pair','credit'):
        agg=out[key]=defaultdict(Counter)
        for r in rows:
            for k,v in r[key].items():
                agg[k].update(v);parts=k.split('/')
                if key in ('pol','credit'):agg[f'{parts[0]}/all/{parts[2]}'].update(v)
                elif key=='pair':agg[f'all/{parts[1]}'].update(v)
    for key in ('hist','diag','selection'):out[key]=sum((Counter(r[key]) for r in rows),Counter())
    for g,z in out['credit'].items():assert out['pol'][g]['vsZ']==z['kept_good']-z['kept_bad']
    assert n['cost']=={k:sum(v[k] for v in out['cost'].values()) for k in ('episodes','steps')}
    with (E/'results.json').open('x',encoding='utf8') as f:json.dump(dict(native=n,pooled=out,sources=rows),f,indent=2,allow_nan=False)
    with (E/'comparison.csv').open('x',encoding='utf-8-sig',newline='') as f:
        cols=('tasks','eligible','new','saved','harmed','vsZ','both','timely','intact','executed_steps')
        w=csv.writer(f);w.writerow(['phase','anchor','strategy',*cols])
        for k,v in out['pol'].items():w.writerow([*k.split('/'),*[v[c] for c in cols]])
    print('verified',dict(n['cost']),dict(out['hist']),dict(out['selection']))
if __name__=='__main__':main()
