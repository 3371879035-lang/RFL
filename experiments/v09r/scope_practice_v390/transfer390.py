from arena390 import E,P9,Study,B,K,Counter,np,json,gzip,read,save,dump,torch,signY,receipt_arrays
from model390 import Learner,pick
from learner389 import encode
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
def dat(p):
    with np.load(p) as f:return {k:f[k] for k in f.files}
def allocate(s,cfg,ph,j):
    n=cfg['phases'][ph]//6;ids0=set()
    for side in (0,1):
        rg=[s.s.arena.allocate(cfg['starts'][ph]+side*cfg['side']+z*cfg['stride']+j*n,n,nm) for z,nm in enumerate(('A','B','C'))]
        ids=[i for tri in zip(*rg) for i in tri];s.s.modes.update(zip(ids,B.old.m.old.prev.prev.old.old.prev.slots(s.seed*53+137*(2*list(cfg['phases']).index(ph)+side)+997*j,len(ids)),strict=True))
        if side:
            for i in ids:s.s.arena.specs[i]=B.legacy_tight(s.s.arena.specs[i])
        ids0.update(ids)
    return ids0
def flatanchors(p,k,nwaves,learner):
    rows=[];meta=[]
    for j in range(max(0,nwaves-64),nwaves):
        d=p/f'{j:03}_practice';req=read(d/'tickets_before_terminals.json');bits=dat(d/'actual.npz')['quad_bits']
        with np.load(d/'ordinary_before.npz') as f:x=f[k+'_t']
        with np.load(d/'forecasts_before.npz') as f:ix=f[k+'_reachable_ix'];x1=f[k+'_t1']
        for h,jj in enumerate(ix):
            r=req[jj];raw=bits[jj]
            if r['k']!=k or r['arm']!='active':continue
            y=[signY(int(b),int(z),r['g']) for b,z in raw]
            if y[0]==y[1]:continue
            rows.extend([x[r['l']],x1[h]]);meta.append(dict(root=r['root'],wave=j,goal=r['g'],a=r['a'],why=r['why'],bits=raw.tolist(),y=y))
    g=np.repeat([m['goal'] for m in meta],2);H=learner.forward(np.array(rows),g)[0] if len(rows) else np.empty((0,learner.cfg['latent']))
    return meta,H.astype(float)
def dists(H,Z):
    return np.sqrt(np.maximum(0,(Z*Z).sum(1)[:,None]+(H*H).sum(1)[None,:]-2*Z@H.T)/max(1,Z.shape[1]))
def features(rec,h,i,p,dist):
    side=h%2;r=rec[h//2];a=r['a'];b,z=r['bits'][side];r0,r1=r['bits'];near=dist[i,h];other=dist[i,h^1];pb=p['pb'][i,b];pr=p['r'][i,a,b,z];v=p['v'][i,a];y=r['y'][side]
    return np.array([1.,near,other-near,pb,pr,pb*pr,abs(y-v),v,float(y),r0[0]!=r1[0],r0[1]!=r1[1],float(side),r['goal']==1,abs(p['ve'][i,a,0]-p['ve'][i,a,1])],float)
def ordering(rng,rec,G,allowed,dist,roots,used,size,pr,coef,cal):
    qs=[];sets=[];skipped=0
    for z0 in rng.permutation(len(rec)):
        if len(sets)>=size:break
        z=int(z0);hist=rec[z];a=hist['a'];g=hist['goal'];options=np.array([int(i) for i in roots if i not in used and allowed[i,a] and G[i]==g],int)
        if len(options)<2:skipped+=1;continue
        near=[];jud=[];sets0={}
        for side in (0,1):
            h=2*z+side;oo=options[np.argsort(dist[options,h],kind='stable')[:max(2,int(np.ceil(np.sqrt(len(options)))))]]
            near.append(oo)
            if cal:jud.append(rng.permutation(oo))
            else:
                weights=np.array([np.clip(features(rec,h,int(i),pr,dist)@coef,0.,1.) for i in oo]);jud.append(oo[np.argsort(-weights,kind='stable')])
        def distinct(ordered,typ):
            # Pair ordered by worst rank, then sum of ranks, then actual combined distance; independent of outcomes.
            candidates=((max(j,l),j+l,dist[i,z*2]+dist[f,z*2+1],int(i),int(f)) for j,i in enumerate(ordered[0]) for l,f in enumerate(ordered[1]) if i!=f)
            item=min(candidates,default=None)
            if item is None:return
            p,q=item[-2:];sets0[typ]=[p,q]
        if cal:
            distinct(near if len(sets)%2==0 else jud,'cal_near' if len(sets)%2==0 else 'cal_lottery')
        else:distinct(near,'near');distinct(jud,'judged')
        if not sets0:skipped+=1;continue
        for typ,ids in sets0.items():
            for side,i in enumerate(ids):qs.append((i,2*z+side,typ,len(sets)))
        used.update(i for ids in sets0.values() for i in ids);sets.append(dict(anchor=z,members=sets0))
    return qs,sets,skipped
def worker(task):
    source,orig,r,cfg,nwaves,wire=task;B.setup_cpu();torch.set_num_threads(1);d=r/str(source);d.mkdir();p=orig/str(source);s=Study(source,cfg,r/'runtime');snap=torch.load(p/'frozen.pt',map_location='cpu',weights_only=False);learn={};rec={};HH={};coef={k:np.zeros(14) for k in K};wconst={k:0. for k in K};decision={};allcost=Counter()
    for k in K:
        learn[k]=Learner.from_state(snap[k+'_active'],cfg);rec[k],HH[k]=flatanchors(p,k,nwaves,learn[k]);save(d/(k+'_confirmed_history.json'),rec[k])
    basis=np.load(p/'000_trial'/'ordinary_before.npz');ids=sorted(set(int(v) for k in K for v in basis[k+'_id']));basis.close();lot=np.random.default_rng(39062839+source);per=lot.permutation(ids);calroots=set(map(int,per[:len(ids)*2//3]));assert calroots.isdisjoint(set(ids)-calroots)
    for name,ph,j in [('calibrate','trial',0),('tryout','trial',0)]+[(f'blind_{b:03}','blind',b) for b in range(cfg['blind_panels'])]:
        cal=name=='calibrate';held=ph=='blind';rd0=p/f'{j:03}_{ph}';dd=d/name;dd.mkdir();raw=dat(rd0/'ordinary_before.npz');to=set();qplan=[];oplan={};oc={};groups={};examples={}
        for ih,k in enumerate(K):
            t=k+'_';x=raw[t+'t'];g=raw[t+'g'];nom=raw[t+'nom'];allow=raw[t+'allow'];ids=raw[t+'id'];ky=raw[t+'ky'];m=learn[k];pr=m.predict(x,g);assert np.allclose(pr['v'],raw[t+'v_active'],atol=2e-6);dist=dists(HH[k],pr['emb'].astype(float));ng=len(g);rr=rec[k];rng=np.random.default_rng(39062839+source*1021+ih*173+j*37+(0 if cal else 2 if held else 1));roots=np.array([i for i,v in enumerate(ids) if held or (v in calroots)==cal],int)
            v={u:pr['v'].copy() for u in ('copy','constant','context')};anchor=np.full((ng,4),-1,int);aw=np.zeros((ng,4));p0=pr['v'];close={}
            for go in (1,2):
                for a in range(4):
                    hs=[h for h in range(len(HH[k])) if rr[h//2]['a']==a and rr[h//2]['goal']==go]
                    if not hs:continue
                    close[go,a]=hs
                    for i in roots[(g[roots]==go)&allow[roots,a]]:
                        h=hs[np.argmin(dist[i,hs])];anchor[i,a]=h;past=rr[h//2]['y'][h%2];w=float(np.clip(features(rr,h,i,pr,dist)@coef[k],0,1));aw[i,a]=w
                        v['copy'][i,a]=past;v['context'][i,a]+=w*(past-p0[i,a]);v['constant'][i,a]+=wconst[k]*(past-p0[i,a])
            used=set();cases=[];sets=[];skip=0
            if cal or held:
                cases,sets,skip=ordering(rng,rr,g,allow,dist,roots,used,(4 if wire else 32) if cal else (4 if wire else 24),pr,coef[k],cal)
                if cal:
                    remaining=[i for i in roots if i not in used and (anchor[i]>=0).any()]
                    for l in rng.permutation(remaining)[:(4 if wire else 12)]:
                        opts=np.flatnonzero((anchor[l]>=0)&allow[l]);a=int(rng.choice(opts));cases.append((int(l),int(anchor[l,a]),'individual',-1))
            for i,h,why,pair in cases:
                ck=tuple(map(int,ky[i]));a=rr[h//2]['a'];hist_y=rr[h//2]['y'][h%2];phi=features(rr,h,i,pr,dist);broad=float(p0[i,a]);w=float(np.clip(phi@coef[k],0,1));wf=wconst[k]
                qplan.append(dict(k=k,i=i,root=ck[0],ky=ck,a=a,g=int(g[i]),anchor=h//2,side=h%2,why=why,pair=pair,historical=hist_y,phi=phi.tolist(),distance=float(dist[i,h]),pred=dict(none=broad,copy=hist_y,constant=broad+wf*(hist_y-broad),context=broad+w*(hist_y-broad)),w=w));to.update([ck+(-1,),ck+(a,)])
            groups[k]=dict(pairs=sets,skipped=skip,roots=len(roots))
            if not cal:
                rawbase=pick(p0,allow);base=raw[t+'a_checked_active'];est={'base':base.copy()}
                for u in v:
                    new=pick(v[u],allow);est[u]=np.where(new==rawbase,base,new)
                oplan[t+'scope']=roots;oplan[t+'ky']=ky[roots];oplan[t+'g']=g[roots];oplan[t+'nearest']=anchor[roots];oplan[t+'borrow_weight']=aw[roots];oplan[t+'raw_active']=rawbase[roots]
                for u,a0 in est.items():
                    oplan[t+u]=a0[roots]
                    for i in roots:
                        ck=tuple(map(int,ky[i]));to.update([ck+(-1,),ck+(int(a0[i]),)])
        save(dd/'pairs_before.json',groups);save(dd/'cases_before.json',qplan);dump(dd/'ordinary_before.npz',oplan)
        # Never open the primary bank's actual (possibly already executed) outcomes until this panel has issued all queries.
        with gzip.open(rd0/'native_routes.jsonl.gz','rt',encoding='utf8') as f:pool={tuple(key):(bits,tr,rc) for key,bits,tr,rc in map(json.loads,f) if tuple(key) in to}
        missing=sorted(to-set(pool));allcost[name+'/reused']+=len(pool);allids=allocate(s,cfg,ph,j) if missing else set()
        with gzip.open(dd/'added_native.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
            for ky in missing:
                assert ky[0] in allids;v,tr,rc=s.factorial_route(ky[0],ky[1:]);ref=pool[ky[:-1]+(-1,)][1:];assert tr[:3]==ref[0][:3] and tr[3][:2]==ref[0][3][:2] and rc[:3]==ref[1][:3]
                pool[ky]=(v,tr,rc);allcost[name+'/new_routes']+=1;allcost[name+'/new_steps']+=len(tr);f.write(json.dumps([ky,v,tr,rc],separators=(',',':'))+'\n')
        if missing:s.free(dict(ids=allids))
        actual=[]
        for z in qplan:
            ky=tuple(z['ky']);b,bt,_=pool[ky+(-1,)];v,tr,_=pool[ky+(z['a'],)];y=signY(b,v,z['g']);actual.append(dict(k=z['k'],root=ky[0],bits=[b,v],y=y,steps=len(bt)+len(tr)))
        save(dd/'case_feedback.json',actual)
        if cal:
            report={}
            for k in K:
                la=[(z,e) for z,e in zip(qplan,actual) if z['k']==k]
                if la:
                    Phi=np.array([z['phi'] for z,_ in la]);diff=np.array([z['historical']-z['pred']['none'] for z,_ in la]);dy=np.array([e['y']-z['pred']['none'] for z,e in la]);X=Phi*diff[:,None];coef[k]=np.linalg.solve(X.T@X+4*np.eye(14),X.T@dy);wconst[k]=float(np.clip(diff@dy/(4+diff@diff),0,1))
                report[k]=dict(n=len(la),constant=wconst[k],beta=coef[k].tolist())
            save(d/'calibrated.json',report)
        else:
            result={}
            for k in K:
                t=k+'_';ky=oplan[t+'ky'];g=oplan[t+'g'];action=RO=('base','copy','constant','context');bz=[pool[tuple(row)+(-1,)][0] for row in ky]
                for u in RO:
                    bits=[pool[tuple(row)+(int(a),)][0] for row,a in zip(ky,oplan[t+u])];steps=sum(len(pool[tuple(row)+(int(a),)][1]) for row,a in zip(ky,oplan[t+u]))
                    y=[signY(b,v,gg) for b,v,gg in zip(bz,bits,g)];result[t+u+'_y']=np.asarray(y,int);result[t+u+'_bits']=np.asarray(bits,int);allcost[name+'/'+k+'/'+u+'_ordinary_steps']+=steps
                result[t+'keep_bits']=np.asarray(bz,int)
                if not held:decision[k]=int(result[t+'context_y'].sum())>max(0,int(result[t+'base_y'].sum()))
            dump(dd/'ordinary_feedback.npz',result)
            if not held:save(d/'adopt.json',decision)
    return allcost
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');w=ap.parse_args().wire;orig=E/('wire1' if w else 'run1');end=read(orig/'exit.json');assert end['complete'];cfg=read(orig/'start.json')['cfg'];r=E/('transfer_wire1' if w else 'transfer1');r.mkdir();(r/'runtime').mkdir();ok=False;total=Counter();save(r/'start.json',dict(design='TRANSFER.md',pins=B.pin([E/'TRANSFER.md',Path(__file__),E/'model390.py',orig/'start.json',orig/'train_end.json'])))
    try:
        with ProcessPoolExecutor(max_workers=min(8,len(cfg['sources']))) as ex:
            for v in ex.map(worker,[(i,orig,r,cfg,end['waves'],w) for i in cfg['sources']]):total.update(v)
        ok=True
    finally:save(r/'exit.json',dict(complete=ok,cost=total))
if __name__=='__main__':main()
