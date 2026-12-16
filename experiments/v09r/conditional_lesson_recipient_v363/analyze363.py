"""Standalone outcome accounting with raw trajectories and independent NumPy gate inference."""
from base363 import *
from analyze361b import independent_book,check_path,effect,play,desc,near,weights,alternatives as alts,neural
from scipy.special import expit
from collections import defaultdict
import hashlib,json,csv
REP=R/'report';I=tuple(C['investigate']);VIEWS=tuple(C['learn']);ORDER=tuple(C['whole_choices'])
def rd(pth):
    with np.load(pth) as d:return {k:d[k] for k in d}
def affine(x,st,k):return x@st[k+'.weight'].T+st[k+'.bias']
def enc(x,st,k):
    a=affine(x,st,k+'.0');return affine(a*expit(a),st,k+'.2')
def gate(st,mode,rx,dx,ev,base,ds):
    qq=enc(np.column_stack((np.zeros_like(rx) if mode=='D' else rx,np.tanh(base/3))),st,'query')
    q=np.column_stack((qq,np.ones(len(qq))))
    z=enc(np.column_stack((np.zeros_like(dx) if mode=='C' else dx,ev)),st,'ticket')
    z0,z1=np.split(z,2,axis=1)
    return (q@z0.T+(q@z1.T)*np.tanh(ds))/np.sqrt(q.shape[1])
def close(a,b):np.testing.assert_allclose(a,b,rtol=5e-5,atol=8e-6)
def project(mem,w,h,m,x,nets):
    ix=np.flatnonzero(mem['wave']<w);W=mem['Ws'][w];hh=mem['h'][ix];ll=mem['l'][ix];y=mem['y'][ix];xx=mem['x'][ix]
    ppost=soft(ll+hh@W);e=np.column_stack((np.eye(3)[y+1],soft(ll),ppost))
    coeff=(y-ppost@V)/C['online_ridge'];ds=(h@hh.T)*coeff;mg=m+h@(W@V)
    if len(m):assert np.max(np.abs(m+ds.sum(1)-mg))<2e-4
    out={'G':mg}
    for k in ('C','D','J','S'):
        mode='J' if k=='S' else k;z=xx
        if k=='S':
            order=np.arange(len(y))
            for v in (-1,0,1):
                val=np.flatnonzero(y==v);order[val]=np.r_[val[-1:],val[:-1]]
            z=xx[order]
        raw=gate(nets[mode],mode,x,z,e,m,ds);out[k]=mg+((2*expit(raw)-1)*ds).sum(1)
    return out
def verify(i):
    setup_cpu();scope=weights(prev359.R/f'{i}_scope.pt');nn=weights(prev361.R/f'{i}_prior.pt');_,prior=models(i)
    ns={k:weights(FIT/f'{i}_{k}.pt') for k in VIEWS};meta=rd(back.EV/f'{i}_meta.npz')
    acq=rd(prev.R/f'{i}_acquisition.npz')['D4'];b=0;w=0;ph='buy';bl=None;chosen=None;seen=set();theta=P=memory=None
    perm=np.random.default_rng((C['seed']+i)*89+17);rand=np.random.default_rng((C['seed']+i)*97+23)
    costs=defaultdict(Counter);pol=defaultdict(Counter);pairs=defaultdict(Counter);diag=Counter();acquired=defaultdict(Counter)
    probe=defaultdict(Counter);selection=Counter();bouts=[];sample={}
    def opened(row):
        ids=row['ids'];assert row['ph']==ph and len(ids)==(C['challenge_wave'] if ph=='challenge' else C[ph+'_per_bout'])
        assert len(ids)==len(set(ids)) and not seen.intersection(ids);seen.update(ids)
        want=[r for z,r in enumerate(ids) if ph in ('try','blind') or row['slot'][z]==1 or (row['slot'][z]==0 and row['planned'][z]<0)]
        costs[ph].update(scheduled=len(ids),prefixes=len(want))
        return dict(row,index={r:k for k,r in enumerate(ids)},want=want,paths=defaultdict(dict))
    def seal(r):
        nonlocal theta,P,memory
        assert r['ph']==ph and r['bout']==b and r['anchor']==C['origins'][b] and not bl['paths']
        js,sel,offer,hh,q,m0=independent_book(r,bl)
        if ph=='buy':
            M=state(i,C['origins'][b]);theta,P=M.theta,M.P
            memory={k:rd(EV/f'{i}_{b}_{k}_memory.npz') for k in I}
            assert all(not obj['Ws'][0].any() for obj in memory.values())
        pre=m0+hh@theta;lev=np.maximum(0.,(hh*(hh@P)).sum(1))**.5;near(pre,r['pre']);d=desc(r,bl,js,q,pre,lev)
        go=np.array([bl['goal'][bl['index'][rid]] for rid in r['ids']],int);co=np.array([bl['arrival']['cohort'][j] for j in js],int)
        act=pre>0;bl.update(seal=r,sel=sel,phi=hh,desc=d,pre=pre,act=act,go=go,co=co)
        if ph=='buy':
            sx=np.column_stack((hh,q[:,2],q[:,0],pre,pre-m0,lev,lev*pre))@acq;near(sx,r['score'])
            assert sorted(j for g in r['groups'] for j in g)==np.flatnonzero(~act).tolist() and r['paid']==[max(g,key=r['score'].__getitem__) for g in r['groups']]
            return
        hx,dx,uy,er=sup;beta=hh@np.linalg.solve(np.linalg.inv(P)+hx.T@hx,hx.T)
        _,full=alts(scope,dx,d,pre,beta,uy,er);near(full,r['full'])
        full=np.array(r['full']);ok=act==(full>0);pub=design(d,pre,full);h,l=prior.read(pub)
        aa,zz=neural(pub.astype('d'),nn);near(h,aa);near(l,zz)
        rx=np.column_stack((d[:,:36],2*act.astype(int)-1));m=l@V;bl.update(h=h,l=l,m=m,x=rx,ok=ok)
        pr=r['perm'];assert pr==perm.permutation(len(act)).tolist();gs={}
        for j in pr:
            if ok[j]:gs.setdefault((go[j],co[j],bool(act[j])),[]).append(j)
        if ph=='challenge':
            assert r['wave']==w
            g=[a[z:z+C['group']] for a in gs.values() for z in range(0,len(a),C['group'])];assert [v['group'] for v in r['tickets']]==g
            tt=memory['T'];ix=tt['wave']<w
            feat=features(pub,h,l,ok,tt['Ws'][w],(tt['h'][ix],tt['l'][ix],tt['y'][ix]),C['online_ridge'])
            close(rank(meta,feat)[:,1],r['scoreT'])
            for v in r['tickets']:assert v['U']==int(rand.choice(v['group'])) and v['T']==max(v['group'],key=r['scoreT'].__getitem__)
            ui=np.array([v['U'] for v in r['tickets']],int);probes={}
            if w:
                for k in I:
                    cc=[project(memory[k],z,h[ui],m[ui],rx[ui],ns) for z in (w-1,w)]
                    for mode in ('G','J'):probes[k+mode]=[(sc[mode]>0).tolist() for sc in cc]
            assert probes==r['probes'];return
        cp=rd(EV/f'{i}_{b}_{ph}_inputs.npz')
        for k,v in [('root',r['ids']),('h',h),('m',m),('x',rx),('orig',act),('ok',ok),('goal',go),('co',co)]:near(cp[k].astype(float),v)
        assert r['retained']==(chosen if ph=='blind' else None)
        assert r['send']['Z']==act.tolist();scores={'O':m}
        for k in I:
            scores.update({k+nm:v for nm,v in project(memory[k],6,h,m,rx,ns).items()})
            if ph=='blind':
                mm=project(memory[k],3,h,m,rx,ns);scores.update({k+nm+'3':mm[nm] for nm in ('G','J')})
        for k,v in scores.items():
            close(r['score'][k],v);assert r['send'][k]==(act^(ok&(np.array(r['score'][k])>0))).tolist()
        if ph=='blind':
            for k in I:
                for arm in ('G','C','D','S','O'):
                    key='O' if arm=='O' else k+arm;expect=act.copy()
                    for gg in gs.values():
                        n=sum(r['send'][k+'J'][j]!=bool(act[j]) for j in gg)
                        js=sorted(gg,key=r['score'][key].__getitem__,reverse=True);expect[js[:n]]=~expect[js[:n]]
                    assert r['send'][k+arm+'eq']==expect.tolist()
    def support(r):
        v=bl['seal'];ix=np.array(v['paid'],int);ids=[v['ids'][j] for j in ix];assert r['rids']==ids
        assert set(bl['paths'])==set(bl['want']);wanted=set(ids)
        for rid,ps in bl['paths'].items():assert set(ps)==({None,(1,v['offer'][bl['sel'][rid]])} if rid in wanted else {None})
        u=[];bill=Counter()
        for j,rid in zip(ix,ids):
            ps=bl['paths'][rid];a=ps[None];t=ps[1,v['offer'][j]];u.append(effect(a['z'],t['z'],bl['go'][j]))
            bill.update(pairs=1,base_steps=len(a['tr']),request_steps=len(t['tr']))
        assert bill==r['bill'] and u==r['u'];diag['initial_shared_pairs']+=len(u)
        u=np.array(u);return bl['phi'][ix],bl['desc'][ix],u,u-bl['pre'][ix]
    def lesson(r):
        book=bl['seal'];tickets=book['tickets'];union=sorted({g[k] for g in tickets for k in I})
        assert {book['ids'][j] for j in union}==set(bl['paths']) and len(union)==r['unique']
        prefix=len(bl['want'])-len(union);assert prefix==r['screen_only_steps'];costs[ph]['screen_only_steps']+=prefix
        truth={};step={}
        for j in union:
            ps=bl['paths'][book['ids'][j]];q=1,book['offer'][j];assert set(ps)=={None,q}
            truth[j]=(1-2*int(bl['act'][j]))*effect(ps[None]['z'],ps[q]['z'],bl['go'][j]);step[j]=len(ps[None]['tr'])+len(ps[q]['tr'])
        for k in I:
            sel=np.array([v[k] for v in tickets]);y=np.array([truth[j] for j in sel],int);m=memory[k];ix=m['wave']==w
            assert np.array_equal(m['root'][ix],np.array(book['ids'])[sel]) and np.array_equal(m['y'][ix],y) and r['arms'][k]['y']==y.tolist()
            for kk in ('h','x','l'):near(m[kk][ix],bl[kk][sel])
            z=m['wave']<=w;pm=m['Ws'][w+1];p0=soft(m['l'][z]+m['h'][z]@pm)
            grad=m['h'][z].T@(p0-np.eye(3)[m['y'][z]+1])+C['online_ridge']*pm
            assert abs(grad).max()<1e-4+3e-7*z.sum() and r['arms'][k]['n']==int(z.sum())
            n=sum(step[j] for j in sel);assert n==r['arms'][k]['pair_steps'] and r['arms'][k]['logical_steps']==n+len(bl['want'])-len(sel)
            acquired[k].update(paid=len(sel),counterexamples=int((y>0).sum()),harm=int((y<0).sum()),neutral=int((y==0).sum()),pair_steps=n,logical_steps=r['arms'][k]['logical_steps'])
        for nm,(oldf,newf) in book['probes'].items():
            yy=np.array([truth[g['U']] for g in tickets]);diff=np.asarray(newf,int)-np.asarray(oldf,int);z=diff*yy
            probe[nm].update(checked=len(yy),changed=int((diff!=0).sum()),better=int((z>0).sum()),worse=int((z<0).sum()),net=int(z.sum()))
        diag.update(waves=1,groups=len(tickets),unique_practice=len(union),consensus_pool=int(bl['ok'].sum()),different_purchases=sum(g['T']!=g['U'] for g in tickets))
    def panel(r):
        book=bl['seal'];rows=bl['arrival']['ids'];assert set(bl['paths'])==set(rows)
        tot=Counter({k:0 for k in ORDER});bill=Counter();yy=np.zeros(len(book['ids']),int);z0=yy.copy();z1=yy.copy()
        tier=C['origins'][b]
        for pos,rid in enumerate(rows):
            irow=bl['index'][rid];st=bl['slot'][irow];g=bl['goal'][irow];j=bl['sel'].get(rid);ps=bl['paths'][rid]
            S=None if st<0 else play(st,bl['planned'][irow] if st==0 else bl['arrival']['planned'][pos])
            req=None if j is None else (1,book['offer'][j]);assert set(ps)=={None,req,S} and (j is None or S is None)
            act={k:(req if j is not None and f[j] else S) for k,f in book['send'].items()}
            if ph=='blind':act.update({('keep' if k=='all' else k):act[z] for k,z in chosen.items()})
            dy=effect(ps[None]['z'],ps[req]['z'],g);val={k:(dy if j is not None and move is not None else 0) for k,move in act.items()}
            ok=j is not None and bl['ok'][j]
            if j is not None:
                yy[j]=(1-2*int(bl['act'][j]))*dy;z0[j]=ps[None]['z'];z1[j]=ps[req]['z'];bill.update(pairs=1,alt_steps=len(ps[req]['tr']))
                for k in ORDER:tot[k]+=val[k]-val['Z']
            for k,move in act.items():
                q=pol[f'{ph}/{tier}/{k}'];ds=val[k]-val['Z'];end=ps[move]['z'];chg=move!=act['Z']
                q.update(tasks=1,eligible=int(j is not None),consensus=int(ok),flip=int(chg),better=int(ds>0),worse=int(ds<0),net=ds,both=int(end==3),timely=int(bool(end&1)),intact=int(bool(end&2)),steps=len(ps[move]['tr']))
                if ok and chg:
                    dr='withdraw' if bl['act'][j] else 'send';q[dr+'_flip']+=1;q[dr+'_better']+=int(ds>0);q[dr+'_worse']+=int(ds<0)
            if ph=='blind':
                for left,right in comparisons:
                    d=val[left]-val[right];changed=act[left]!=act[right];new=act[left]!=act['Z']
                    q=pairs[f'{tier}/{left}-{right}'];q.update(changed=int(changed),better=int(d>0),worse=int(d<0),net=d,both=int(ps[act[left]]['z']==3)-int(ps[act[right]]['z']==3))
                    if d:
                        q[('new' if new else 'undo')+('_help' if d>0 else '_hurt')]+=1
                        if left in ('UJ','TJ') and right in ('UG','TG'):
                            kk=left+('+' if d>0 else '-')
                            if kk not in sample:sample[kk]=dict(bout=b,root=rid,goal=g,original=act['Z'] is not None,original_margin=book['score']['O'][j],
                                full=act[right] is not None,gated=act[left] is not None,full_margin=book['score'][right][j],
                                gated_margin=book['score'][left][j],base_state=z0[j].item(),request_state=z1[j].item())
        assert tot==r['relative'] and bill==r['bill']
        if ph=='blind':np.savez_compressed(REP/f'{i}_{b}_blind_truth.npz',root=book['ids'],y=yy,z0=z0,z1=z1)
        return dict(tot)
    comparisons=[]
    for k in I:
        comparisons.extend((k+'J',q) for q in ['Z','O',*[k+t for t in ('G','C','D','S','Geq','Ceq','Deq','Seq','Oeq','J3')]])
        comparisons.append((k+'G',k+'G3'))
    comparisons+= [('keep','Z'),('UJ_or_UG','UG'),('TJ_or_TG','TG'),('TJ_or_Z','Z'),('TJ','UJ')]
    with gzip.open(EV/f'{i}.jsonl.gz','rt',encoding='utf8') as f:
        for line in f:
            r=json.loads(line);e=r['ev']
            if e=='origin':assert r['i']==i and r['seed']==C['seed']+i
            elif e=='open':assert bl is None;bl=opened(r)
            elif e=='arrive':
                assert r['ids']==bl['want'] and not bl['paths'];bl.update(arrival=r,reached={v:j for j,v in enumerate(r['ids'])})
            elif e in ('buy_seal','challenge_seal','panel_seal'):seal(r)
            elif e=='path':
                rid=r['r'];ps=bl['paths'][rid];k=check_path(r,bl['op'][bl['index'][rid]],bl['arrival']['obs'][bl['reached'][rid]],ps)
                assert 'seal' in bl and r['ph']==ph and k not in ps and (k is None)==(not ps);ps[k]=r;costs[ph].update(episodes=1,steps=len(r['tr']))
            elif e=='support':assert ph=='buy';sup=support(r);bl=None;ph='challenge';w=0
            elif e=='experience_update':
                assert ph=='challenge' and b==r['bout'] and w==r['wave'];lesson(r);bl=None;w+=1
                if w==C['waves']:ph='try'
            elif e=='panel_end':
                assert ph==r['ph'] and b==r['bout'];x=panel(r);bl=None
                if ph=='try':tr=x;ph='selection'
                else:bouts.append(dict(bout=b,tier=C['origins'][b],tryout=tr,chosen=chosen,blind=x));ph='buy';b+=1;chosen=None
            elif e=='retain':
                assert ph=='selection' and b==r['bout'] and tr==r['relative']
                chosen={k:max(v,key=tr.__getitem__) for k,v in [('all',ORDER),('UJ_or_UG',('UG','UJ')),('TJ_or_TG',('TG','TJ')),('TJ_or_Z',('Z','TJ'))]}
                assert chosen==r['chosen'];selection.update(k+'/'+v for k,v in chosen.items());ph='blind'
            elif e=='end':
                assert b==8 and ph=='buy' and bl is None
                for k in ('episodes','steps','screen_only_steps'):assert sum(c[k] for c in costs.values())==r['cost'][k]
            else:raise ValueError(e)
    return dict(i=i,diag=diag,cost=costs,acquired=acquired,probe=probe,policy=pol,pairs=pairs,selection=selection,bouts=bouts,examples=sample)
def main():
    n=read(EV/'exit.json');assert n['complete'];REP.mkdir();st=time.monotonic()
    try:
        for f in (D/'start.json',FIT/'start.json',EV/'start.json'):
            for p,h in read(f)['pins'].items():assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h
        with ProcessPoolExecutor(max_workers=C['workers']) as pool:rows=list(pool.map(verify,C['sources']))
        data={}
        for key in ('cost','acquired','probe','policy','pairs'):
            d=data[key]=defaultdict(Counter)
            for row in rows:
                for k,v in row[key].items():
                    d[k].update(v);parts=k.split('/')
                    if key=='policy':d[parts[0]+'/all/'+parts[2]].update(v)
                    elif key=='pairs':d['all/'+parts[1]].update(v)
        for key in ('diag','selection'):
            data[key]=Counter()
            for row in rows:data[key].update(row[key])
        for k in ('episodes','steps','screen_only_steps'):assert n['cost'][k]==sum(v[k] for v in data['cost'].values())
        for v in data['policy'].values():assert v['net']==v['better']-v['worse']
        with (E/'results.json').open('x',encoding='utf8') as f:json.dump(dict(native=n,pooled=data,by_source=rows),f,indent=2,allow_nan=False)
        with (E/'comparison.csv').open('x',encoding='utf-8-sig',newline='') as f:
            w=csv.writer(f);cols=('tasks','eligible','consensus','flip','better','worse','net','both','timely','intact','steps')
            w.writerow(['phase','origin','strategy',*cols])
            for k,v in data['policy'].items():w.writerow([*k.split('/'),*[v[z] for z in cols]])
        save(REP/'exit.json',dict(complete=True,sources=len(rows),seconds=time.monotonic()-st));print('full evaluation verified',data['diag'])
    except Exception:
        (REP/'failure.txt').write_text(traceback.format_exc(),encoding='utf8');raise
if __name__=='__main__':main()
