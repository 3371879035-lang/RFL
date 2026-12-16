"""Reconstruct prospective model judgements and held consequences from the actual new alternative trajectories."""
from check364 import *
from archive364 import HIST
from analyze361b import independent_book,desc,check_path,effect,play,near,alternatives as alts,neural
from rfl_conditional_bundle_credit_v364 import interactions
from collections import defaultdict
import json,csv,hashlib
REP=R/'report';I=C['investigate']
def verify(i):
    setup_cpu();ns={k:weights(FIT/f'{i}_{k}.pt') for k in C['learn']};jnet=weights(last.FIT/f'{i}_J.pt')
    sn=weights(prev359.R/f'{i}_scope.pt');nn=weights(prev361.R/f'{i}_prior.pt');_,pr=models(i)
    perm=np.random.default_rng((C['seed']+i)*89+17);b=0;ph='try';seen=set();chosen=None;bl=None;H={};M={};sup=None
    pol=defaultdict(Counter);pair=defaultdict(Counter);mech=defaultdict(Counter);cost=defaultdict(Counter);selected=defaultdict(Counter)
    selperformance=defaultdict(Counter);ex={};bouts=[];records=[]
    def open_(r):
        nonlocal H,M,sup
        ids=r['ids'];assert ph==r['ph'] and len(ids)==len(set(ids))==C[ph+'_per_bout'] and not seen.intersection(ids);seen.update(ids)
        if ph=='try':
            H={k:rd(HIST/f'{i}_{b}_{k}_6.npz') for k in I};M={k:rd(HIST/f'{i}_{b}_{k}_3.npz') for k in I}
            for state0 in [*H.values(),*M.values()]:check_catalog(state0)
            sup=rd(HIST/f'{i}_{b}_support.npz')
            for k in I:assert not set(ids)&(set(H[k]['root'])|set(sup['r']))
        cost[ph]['scheduled']+=len(ids)
        return dict(r,index={z:j for j,z in enumerate(ids)},paths=defaultdict(dict))
    def seal(r):
        assert r['ph']==ph and r['bout']==b and r['anchor']==C['origins'][b] and not bl['paths']
        assert r['retained']==(chosen if ph=='blind' else None)
        js,sel,off,hh,q,m0=independent_book(r,bl);mm=state(i,C['origins'][b]);P=mm.P
        pre=m0+hh@mm.theta;near(pre,r['pre']);d=desc(r,bl,js,q,pre,np.maximum(0,(hh*(hh@P)).sum(1))**.5)
        hx=sup['phi'];beta=hh@np.linalg.solve(np.linalg.inv(P)+hx.T@hx,hx.T)
        _,full=alts(sn,sup['x'],d,pre,beta,sup['u'],sup['e']);near(full,r['full']);pub=design(d,pre,np.array(r['full']))
        h,l=pr.read(pub);hn,ln=neural(pub.astype('d'),nn);near(hn,h);near(ln,l)
        a=pre>0;ok=a==(np.array(r['full'])>0);x=np.c_[d[:,:36],np.where(a,1,-1)];m=l@V
        go=np.array([bl['goal'][bl['index'][rr]] for rr in r['ids']]);co=np.asarray(bl['arrival']['cohort'])[js]
        sl=rd(EV/f'{i}_{b}_{ph}_sealed.npz');flips={'Z':np.zeros(len(a),bool),'O':ok&(m>0)};books={}
        for k,z in [('root',r['ids']),('h',h),('l',l),('x',x),('ok',ok),('orig',a),('goal',go),('co',co)]:near(sl[k].astype(float),z)
        pp=r['perm'];assert pp==perm.permutation(len(h)).tolist()
        for k,st in H.items():
            mg,cat,flip,qs=scores(st,h,m,x,ns);g=ok&(mg>0);reach=ok&flip.any(1);single=ok&flip[:,(st['kind']&1)!=0].any(1)
            assert r['scope'][k]['valid']==reach.tolist() and r['scope'][k]['single']==single.tolist()
            cc=ok[:,None]&cat
            assert np.array_equal(np.packbits(cc,axis=1,bitorder='little'),sl[k]);flips[k+'G']=g;flips[k+'J']=ok&(oldscore(st,h,m,x,jnet)>0)
            for nm,vals in qs.items():
                observed=np.asarray(r['q'][k+nm]);close(vals,observed);flips[k+nm]=g^(reach&(observed>0))
            flips[k+'F1']=g^(single&(np.array(r['q'][k+'F'])>0))
            books[k]=dict(g=g,ms=cat,cc=cc,v=reach,one=single,mg=mg,flip=flip)
            if ph=='blind':
                ms,ca,ff,sm=scores(M[k],h,m,x,ns);gg=ok&(ms>0)
                flips[k+'G3']=gg;flips[k+'F3']=gg^(ok&ff.any(1)&(sm['F']>0))
                strata={}
                for j in pp:
                    if reach[j]:strata.setdefault((int(go[j]),int(co[j]),bool(a[j]),bool(g[j])),[]).append(j)
                qmi=flips[k+'F']^g
                for nm in ('R','A','S','random'):
                    zz=g.copy()
                    for ix in strata.values():
                        want=int(qmi[ix].sum());ordered=ix if nm=='random' else sorted(ix,key=r['q'][k+nm].__getitem__,reverse=True)
                        zz[ordered[:want]]=~zz[ordered[:want]]
                    flips[k+nm+'eq']=zz
                for nm in ('E','E1'):
                    sel0=chosen['fixed'][k+nm];flips[k+nm]=g if sel0<0 else cc[:,sel0]
        if ph=='blind':
            for name,who in chosen['complete'].items():flips[name]=flips[who]
        assert flips.keys()==r['send'].keys()
        for k,v in flips.items():assert (a^v).tolist()==r['send'][k],k
        bl.update(seal=r,sel=sel,h=h,l=l,m=m,x=x,ok=ok,act=a,go=go,co=co,books=books,flips=flips)
    def panel(r):
        v=bl['seal'];ar=bl['arrival'];ids=v['ids'];n=len(ids);goal=bl['go'];a=bl['act'];ok=bl['ok'];ff=bl['flips']
        assert set(bl['paths'])==set(ar['ids'])
        yy=np.zeros(n,int);u=np.zeros(n,int);z0=yy.copy();z1=yy.copy();steps0=yy.copy();steps1=yy.copy();fixed=Counter();bill=Counter()
        for m0,rr in enumerate(ar['ids']):
            j=bl['sel'].get(rr);z=bl['index'][rr];t=bl['slot'][z];S=None if t<0 else play(t,bl['planned'][z] if t==0 else ar['planned'][m0]);paths=bl['paths'][rr]
            req=None if j is None else (1,v['offer'][j]);assert set(paths)=={None,S,req} and (req is None or S is None)
            if j is None:
                f=paths[S];z=f['z'];fixed.update(both=int(z==3),timely=int(bool(z&1)),intact=int(bool(z&2)),steps=len(f['tr']))
            else:
                p0,p1=paths[None],paths[req];z0[j]=p0['z'];z1[j]=p1['z'];u[j]=effect(p0['z'],p1['z'],goal[j])
                steps0[j]=len(p0['tr']);steps1[j]=len(p1['tr']);bill.update(pairs=1,alt_steps=len(p1['tr']))
        yy=(1-2*a.astype(int))*u;ends={};net={};tier=C['origins'][b]
        for k,flip in ff.items():
            sent=a^flip;terminal=np.where(sent,z1,z0);ends[k]=terminal;v0=flip*yy;net[k]=int(v0.sum());q=pol[f'{ph}/{tier}/{k}']
            q.update(tasks=len(ar['ids']),late=n,consensus=int(ok.sum()),flip=int(flip.sum()),better=int((v0>0).sum()),worse=int((v0<0).sum()),net=net[k],
                both=fixed['both']+int((terminal==3).sum()),timely=fixed['timely']+int(((terminal&1)!=0).sum()),
                intact=fixed['intact']+int(((terminal&2)!=0).sum()),steps=fixed['steps']+int(np.where(sent,steps1,steps0).sum()))
            for nm,g in [('send',~a),('withdraw',a)]:
                q[nm+'_flip']+=int((flip&g).sum());q[nm+'_net']+=int(v0[g].sum())
        assert all(net[k]==z for k,z in r['relative'].items()) and bill==r['bill'];rel={};cmp=[]
        for k,cc in bl['books'].items():
            st=H[k];d=(cc['cc'].astype(int).T@yy)-net[k+'G'];assert d.tolist()==r['all_omit_vs_full'][k];rel[k]=d
            if ph=='try':continue
            cmp.extend([(k+'F',k+v) for v in ('G','R','A','S','F1','J','F3','Req','Aeq','Seq','randomeq','E')])
            cmp.extend([(k+v,k+'G') for v in ('E','E1','R','A','S','J','F_or_G')]);cmp.extend([(k+'F_or_R',k+'R'),(k+'E',k+'E1')])
            active=cc['v'];one=cc['one'];only=active&~one;target=(1-2*cc['g'].astype(int))*yy;dg=ff[k+'F']^cc['g'];nwit=cc['flip'].sum(1)
            me=mech[k];me.update(consensus=int(ok.sum()),reachable=int(active.sum()),single=int(one.sum()),group_only=int(only.sum()),positive=int(((target>0)&active).sum()),
                negative=int(((target<0)&active).sum()),neutral=int(((target==0)&active).sum()),witness_mentions=int(nwit[active].sum()),multi=int(((nwit>1)&active).sum()),at_least_ten=int(((nwit>=10)&active).sum()),
                group_only_switched=int((dg&only).sum()),group_only_better=int((dg&only&(target>0)).sum()),group_only_worse=int((dg&only&(target<0)).sum()))
            me.update(interactions(st,cc['ms'][ok].astype(float)-.5,cc['mg'][ok],yy[ok]))
            # The old prefix comparison uses exactly the same last-wave ticket and same new receivers.
            orig=rd(last.EV/f'{i}_{b}_{k}_memory.npz');lastwave=orig['wave']==5;older=np.flatnonzero(~lastwave);jj=np.flatnonzero(lastwave)
            base_old=bl['m']+bl['h']@(orig['Ws'][5]@V);ds=[]
            for j in jj:
                ix=np.r_[older,j];W,_=adapt(orig['h'][ix],orig['l'][ix],orig['y'][ix],C['online_ridge']);ds.append(W@V)
            first=(bl['m'][:,None]+bl['h']@np.stack(ds,axis=1)>0).astype('i1')-(base_old>0).astype('i1')[:,None]
            inds=[int(np.flatnonzero(st['mask'][:,j]&((st['kind']&1)!=0))[0]) for j in jj]
            cond=cc['g'].astype('i1')[:,None]-cc['cc'][:,inds].astype('i1')
            before=first[ok]*yy[ok,None];after=cond[ok]*yy[ok,None]
            me.update(add_first_nonzero=int((before!=0).sum()),in_batch_nonzero=int((after!=0).sum()),
                old_now_zero=int(((before!=0)&(after==0)).sum()),new_only=int(((before==0)&(after!=0)).sum()),
                opposite=int((after*before<0).sum()),same_nonzero=int((after*before>0).sum()))
            for j in np.flatnonzero(dg & (target!=0)):
                key=k+('help' if target[j]>0 else 'hurt')
                if key not in ex:
                    tags=np.flatnonzero(cc['flip'][j]);p0=int(tags[0]);ex[key]=dict(source=i,bout=b,receiver=ids[j],full_sends=bool(a[j]^cc['g'][j]),new_sends=bool(a[j]^ff[k+'F'][j]),
                        candidates_switching=len(tags),some_witness_roots=st['root'][st['mask'][p0]].tolist(),goal=int(goal[j]),no_request=int(z0[j]),request=int(z1[j]),q=float(v['q'][k+'F'][j]))
            records.append(dict(family=k,root=np.asarray(ids)[active],target=target[active],**{z:np.asarray(v['q'][k+z])[active] for z in ('R','A','F','S')}))
            for nm in ('E','E1'):
                j=chosen['fixed'][k+nm];ct=selperformance[k+nm];t0=0 if j==-1 else int(trydif[k][j]);v1=0 if j==-1 else int(d[j])
                ct.update(bouts=1,changed_policy=int(j!=-1),try_gain=t0,blind_gain=v1,pos=int(v1>0),neg=int(v1<0),flat=int(v1==0))
                if j!=-1:
                    nremove=int(st['mask'][j].sum());ct['omit_one' if nremove==1 else 'omit_pair' if nremove==2 else 'omit_larger']+=1
        if ph=='blind':
            cmp.extend([('keep','Z'),('UF','TF')])
            for left,right in cmp:
                gain=(ff[left].astype(int)-ff[right].astype(int))*yy;d=ff[left]^ff[right];q=pair[f'{tier}/{left}-{right}']
                q.update(different=int(d.sum()),better=int((gain>0).sum()),worse=int((gain<0).sum()),net=int(gain.sum()),
                    both=int((ends[left]==3).sum()-(ends[right]==3).sum()))
            np.savez_compressed(REP/f'{i}_{b}_actual.npz',root=ids,y=yy,z0=z0,z1=z1)
        return net,rel
    with gzip.open(EV/f'{i}.jsonl.gz','rt',encoding='utf8') as stream:
        for ln in stream:
            r=json.loads(ln);ev=r['ev']
            if ev=='origin':assert r['seed']==C['seed']+i and r['i']==i
            elif ev=='open':assert bl is None;bl=open_(r)
            elif ev=='arrive':assert r['ids']==bl['ids'] and not bl['paths'];bl.update(arrival=r,reached={x:j for j,x in enumerate(r['ids'])})
            elif ev=='panel_seal':seal(r)
            elif ev=='path':
                rid=r['r'];ps=bl['paths'][rid];key=check_path(r,bl['op'][bl['index'][rid]],bl['arrival']['obs'][bl['reached'][rid]],ps)
                assert 'seal' in bl and r['ph']==ph and key not in ps and (key is None)==(not ps);ps[key]=r;cost[ph].update(episodes=1,steps=len(r['tr']))
            elif ev=='panel_end':
                assert r['ph']==ph and r['bout']==b;res,dif=panel(r);bl=None
                if ph=='try':trial=res;trydif=dif;ph='choose'
                else:bouts.append(dict(b=b,tryout=trial,selection=chosen,blind=res));ph='try';b+=1;chosen=None
            elif ev=='retain':
                assert ph=='choose' and b==r['bout'];choices0={'keep':C['choice'],**{k+'F_or_G':(k+'G',k+'F') for k in I},**{k+'F_or_R':(k+'R',k+'F') for k in I}}
                fixed={}
                for k in I:
                    for nm,t in [('E',0),('E1',1)]:fixed[k+nm]=choices(trydif[k],H[k],t)
                chosen=dict(complete={k:max(v,key=trial.__getitem__) for k,v in choices0.items()},fixed=fixed)
                assert r['chosen']==chosen
                for k,v in chosen['complete'].items():selected[k][v]+=1
                ph='blind'
            elif ev=='end':assert b==8 and ph=='try' and r['cost']['episodes']==sum(v['episodes'] for v in cost.values()) and r['cost']['steps']==sum(v['steps'] for v in cost.values())
            else:raise ValueError(ev)
    for k in I:
        rec=[v for v in records if v['family']==k]
        np.savez_compressed(REP/f'{i}_{k}_prospective_scores.npz',**{z:np.concatenate([v[z] for v in rec]) for z in ('target','root','R','A','F','S')})
    return dict(i=i,policy=pol,pair=pair,mechanism=mech,cost=cost,selection=selected,fixed=selperformance,bouts=bouts,examples=ex)
def main():
    n=read(EV/'exit.json');assert n['complete'];REP.mkdir();st=time.monotonic()
    try:
        for z in (D/'start.json',HIST/'start.json',FIT/'start.json',EV/'start.json'):
            for path,h in read(z)['pins'].items():assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==h
        with ProcessPoolExecutor(max_workers=C['workers']) as p:list0=list(p.map(verify,C['sources']))
        data={}
        for key in ('policy','pair','mechanism','cost','selection','fixed'):
            d=data[key]=defaultdict(Counter)
            for row in list0:
                for k,v in row[key].items():
                    d[k].update(v);a=k.split('/')
                    if key=='policy':d[a[0]+'/all/'+a[2]].update(v)
                    if key=='pair':d['all/'+a[1]].update(v)
        assert sum(v['episodes'] for v in data['cost'].values())==n['cost']['episodes'] and sum(v['steps'] for v in data['cost'].values())==n['cost']['steps']
        for v in data['policy'].values():assert v['net']==v['better']-v['worse']
        with (E/'results.json').open('x',encoding='utf8') as f:json.dump(dict(native=n,pooled=data,by_source=list0),f,indent=2,allow_nan=False)
        with (E/'comparison.csv').open('x',encoding='utf-8-sig',newline='') as f:
            wr=csv.writer(f);names=('tasks','late','consensus','flip','better','worse','net','both','timely','intact','steps')
            wr.writerow(['phase','origin','arm',*names])
            for k,v in data['policy'].items():wr.writerow([*k.split('/'),*[v[n0] for n0 in names]])
        save(REP/'exit.json',dict(complete=True,seconds=time.monotonic()-st,sources=len(list0)));print('verified',dict(data['cost']))
    except Exception:
        (REP/'failure.txt').write_text(traceback.format_exc(),encoding='utf8');raise
if __name__=='__main__':main()
