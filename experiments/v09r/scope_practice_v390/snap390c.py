"""All new actions sealed before opening consequences. No network fit and no repeated historical banks."""
from transfer390 import E,P9,Study,B,K,Counter,np,json,gzip,read,save,dump,torch,signY,receipt_arrays,Learner,pick,dat,allocate,ProcessPoolExecutor,Path,argparse
from model390 import utility,default,yof
from learner389 import design
from read390 import measure,scores,cross
from collections import defaultdict
from policy390 import PublicPolicy
def uncoupled(h,x):
    # Retain both full endpoint marginals, except known diagonal for the identical keep operation.
    zr=np.einsum('nb,nabz->naz',h['pb'],h['r']);new=np.broadcast_to(zr[:,:,None,:],h['r'].shape).copy()
    new[np.arange(len(x)),default(x)]=np.eye(4);assert np.allclose(zr,np.einsum('nb,nabz->naz',h['pb'],new))
    return new
def snapshot(args):
    i,orig,transfer,r,cfg,stamps=args;B.setup_cpu();torch.set_num_threads(1);d=r/str(i);d.mkdir();p=orig/str(i);models={};trust={};native=None
    for stamp in stamps:
        f=torch.load(p/(stamp+'.pt'),map_location='cpu',weights_only=False)
        for k in K:models[stamp,k]=Learner.from_state(f[k+'_active'],cfg);trust[stamp,k]=f[k+'_trust_active']
    frozenf=torch.load(p/'frozen.pt',map_location='cpu',weights_only=False);public={k:PublicPolicy(orig,i,k,saved=frozenf) for k in K}
    tot=Counter();CO=defaultdict(Counter);crossings=defaultdict(Counter);qc=defaultdict(Counter);examples=[]
    for j in range(cfg['blind_panels']):
        dd=d/f'{j:03}';dd.mkdir();b=p/f'{j:03}_blind';raw=dat(b/'ordinary_before.npz');ff=dat(b/'forecasts_before.npz');req=read(b/'tickets_before_terminals.json');ar={};qp={};to=set()
        for k in K:
            key=k+'_';x=raw[key+'t'];g=raw[key+'g'];nom=raw[key+'nom'];inc=raw[key+'a_inc389'];al=raw[key+'allow'];ii=ff[key+'reachable_ix'];sel=np.array([a for a,jj in enumerate(ii) if req[jj]['k']==k and req[jj]['arm']=='audit'],int);ids=ii[sel];l=np.array([req[jj]['l'] for jj in ids],int);a=np.array([req[jj]['a'] for jj in ids],int);x1=ff[key+'t1'][sel];qp[k+'_ix']=ids
            for stamp in stamps:
                m=models[stamp,k];h=m.predict(x,g);h1=m.predict(x1,g[l]);v=h['v'];c=pick(v,al);chk=np.where(design(v,inc,c,g)@trust[stamp,k]>0,c,inc)
                for nm,cs in [('raw',c),('checked',chk)]:
                    t=stamp+'_'+k+'_'+nm;ar[t]=cs
                    for ky,u in zip(raw[key+'ky'],cs):to.add(tuple(ky)+(int(u),))
                if stamp=='frozen':
                    assert np.allclose(v,raw[key+'v_active'],atol=2e-6) and np.array_equal(c,raw[key+'a_active']) and np.array_equal(chk,raw[key+'a_checked_active'])
                ps=np.stack((h['pb'][l],h1['pb']),1);rs=np.stack((h['r'][l,a],h1['r'][np.arange(len(a)),a]),1);qp[stamp+'_'+k+'_pb']=ps;qp[stamp+'_'+k+'_r']=rs
                if stamp=='frozen':
                    unc=uncoupled(h,x);unc1=uncoupled(h1,x1);U=utility(g);vv=np.einsum('nb,nabz,nbz->na',h['pb'],unc,U);cmd=pick(vv,al);ar[k+'_decor']=cmd;ar[k+'_decor_v']=vv;qp[k+'_decor_r']=np.stack((unc[l,a],unc1[np.arange(len(a)),a]),1)
                    for ky,u in zip(raw[key+'ky'],cmd):to.add(tuple(ky)+(int(u),))
            for ky in raw[key+'ky']:to.add(tuple(ky)+(-1,))
        dump(dd/'decisions_before.npz',ar);dump(dd/'question_forecasts_before.npz',qp)
        with gzip.open(b/'native_routes.jsonl.gz','rt',encoding='utf8') as f:pool={tuple(ky):(v,tr,rc) for ky,v,tr,rc in map(json.loads,f) if tuple(ky) in to}
        with gzip.open(transfer/str(i)/f'blind_{j:03}'/'added_native.jsonl.gz','rt',encoding='utf8') as f:
            for ky,v,tr,rc in map(json.loads,f):
                if tuple(ky) in to:pool[tuple(ky)]=v,tr,rc
        if r.name=='snap_wire2':
            # The first wire captured its native paths before the JSON scalar failed to serialize. Reuse them.
            with gzip.open(E/'snap_wire1'/str(i)/f'{j:03}'/'added.jsonl.gz','rt',encoding='utf8') as f:
                for ky,v,tr,rc in map(json.loads,f):
                    if tuple(ky) in to:pool[tuple(ky)]=v,tr,rc
        if r.name=='snap2':
            first=E/'snap1'/str(i)/f'{j:03}'
            if first.exists():
                for file,issued in [('decisions_before.npz',ar),('question_forecasts_before.npz',qp)]:
                    with np.load(first/file) as previous:
                        assert set(previous.files)==set(issued) and all(np.array_equal(previous[n],issued[n]) for n in issued)
                with gzip.open(first/'added.jsonl.gz','rt',encoding='utf8') as kept:
                    for ky,v,tr,rc in map(json.loads,kept):
                        if tuple(ky) in to:pool[tuple(ky)]=v,tr,rc
                tot['old_panel_issuance_equal']+=1
        missing=sorted(tuple(map(int,row)) for row in to-pool.keys());tot['reused']+=len(pool);tot['missing']+=len(missing)
        if missing:
            if native is None:native=Study(i,cfg,r/'runtime')
            roots=allocate(native,cfg,'blind',j)
        with gzip.open(dd/'added.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
            for ky in missing:
                assert ky[0] in roots;bits,tr,rc=native.factorial_route(ky[0],ky[1:]);_,tr0,rc0=pool[ky[:-1]+(-1,)];assert tr[:3]==tr0[:3] and tr[3][:2]==tr0[3][:2] and rc[:3]==rc0[:3];tot['added_steps']+=len(tr);pool[ky]=bits,tr,rc;f.write(json.dumps([ky,bits,tr,rc],separators=(',',':'))+'\n')
        if missing:native.free(dict(ids=roots))
        qbits=dat(b/'actual.npz')['quad_bits'];out={}
        for k in K:
            t=k+'_';g=raw[t+'g'];ids=qp[t+'ix'];xy=qbits[ids];gg=np.array([req[jj]['g'] for jj in ids]);keys=[tuple(v) for v in raw[t+'ky']];bits=np.array([pool[ky+(-1,)][0] for ky in keys]);yys={}
            for stamp in stamps:
                pp=qp[stamp+'_'+k+'_pb'];rr=qp[stamp+'_'+k+'_r'];measure(qc[k+'/'+stamp],pp,rr,gg,xy[:,:,0],xy[:,:,1])
                for z0 in ('raw','checked'):
                    lab=stamp+'_'+k+'_'+z0;cs=ar[lab];v=np.array([pool[ky+(int(u),)][0] for ky,u in zip(keys,cs)]);ys=yof(bits,v,g);scores(CO[k+'/'+stamp+'/'+z0],cs,ys);out[lab]=v;yys[stamp+'/'+z0]=ys
            cs=ar[t+'decor'];v=np.array([pool[ky+(int(u),)][0] for ky,u in zip(keys,cs)]);yy=yof(bits,v,g);out[t+'decor']=v;scores(CO[k+'/decor'],cs,yy);measure(qc[k+'/decor'],qp['frozen_'+k+'_pb'],qp[t+'decor_r'],gg,xy[:,:,0],xy[:,:,1])
            ca=ar['frozen_'+k+'_raw'];ya=yys['frozen/raw'];cross(crossings[k+'/joint>decor'],ca,cs,ya,yy)
            for stamp in stamps[:-1]:cross(crossings[k+'/final>'+stamp],ca,ar[stamp+'_'+k+'_raw'],ya,yys[stamp+'/raw'])
            for idx in np.flatnonzero((ca!=cs)&(ya!=yy))[:6]:examples.append(dict(i=i,k=k,panel=j,root=int(keys[idx][0]),goal=int(g[idx]),keep=int(bits[idx]),joint=int(ca[idx]),decor=int(cs[idx]),y_joint=int(ya[idx]),y_decor=int(yy[idx]),v_joint=raw[t+'v_active'][idx].tolist(),v_decor=ar[t+'decor_v'][idx].tolist()))
            # Public API independent reconstruction from executed public trace, not from the pre-encoded learner matrix.
            sel=np.arange(min(12,len(g)));obs=[];q=[];e=[]
            for l in sel:
                _,tr,rc=pool[keys[l]+(-1,)];o,q0,e0=receipt_arrays(tr,rc);obs.append(o);q.append(q0);e.append(e0)
            for role in ('inc389','previous389','retained387','active','uniform','global','equal','scalar','checked_active','checked_uniform','checked_global','checked_equal','checked_scalar','selected'):
                z=public[k].third(g[sel],obs,q,e,np.full(len(sel),-1),np.ones(len(sel),bool),role);rr0=role if role!='selected' else ('checked_active' if public[k].keep else 'inc389')
                assert np.array_equal(z,raw[t+'a_'+rr0][sel]);tot['public_command_checks']+=len(sel)
            tot['public_inputs']+=len(sel)
        dump(dd/'actual_bits.npz',out)
    result=dict(scores=CO,compares=crossings,forecast=qc,cost=tot,examples=examples);save(d/'report.json',result);return result
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');w=ap.parse_args().wire;orig=E/('wire1' if w else 'run1');x=E/('transfer_wire1' if w else 'transfer1');end=read(orig/'exit.json');assert end['complete'] and read(x/'exit.json')['complete'];cfg=read(orig/'start.json')['cfg'];r=E/('snap_wire2' if w else 'snap2');r.mkdir();(r/'runtime').mkdir();stamps=['frozen'] if w else ['initial','at_700','at_1400','frozen'];summary={n:defaultdict(Counter) for n in ('scores','compares','forecast')};co=Counter();ok=False;save(r/'start.json',dict(stamps=stamps,pins=B.pin([E/'COUPLING.md',E/'MEASURE.md',E/'policy390.py',Path(__file__),orig/'train_end.json'])))
    try:
        with ProcessPoolExecutor(max_workers=min(6,len(cfg['sources']))) as ex:
            for a in ex.map(snapshot,[(i,orig,x,r,cfg,stamps) for i in cfg['sources']]):
                co.update(a['cost'])
                for n,D in summary.items():
                    for nm,v in a[n].items():D[nm].update(v)
        save(r/'summary.json',summary);ok=True
    finally:save(r/'exit.json',dict(complete=ok,cost=co))
if __name__=='__main__':main()
