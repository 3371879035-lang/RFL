from transfer390 import E,Study,B,K,Counter,np,json,gzip,read,save,dump,torch,Learner,pick,dat,allocate,ProcessPoolExecutor,Path,argparse
from collections import defaultdict
from model390 import Weight,default,utility,yof
from learner389 import design
from read390 import measure,scores,cross
def mixed(b,r,cb,cr,ps,rs):
    wb=b(cb);wr=r(cr)
    return wb,wr,np.einsum('...e,...eb->...b',wb,ps),np.einsum('...e,...ebz->...bz',wr,rs)
def step(models,cb,cr,ps,rs,b,z,non,linked):
    n=len(b);N=n*2;rw=np.arange(N);wb,wr,p,r=mixed(*models,cb,cr,ps,rs);p=p.reshape(N,4);r=r.reshape(N,4,4);PS=ps.reshape(N,3,4);RS=rs.reshape(N,3,4,4);likesB=[];likesR=[];products=[]
    for bx,zx in [(b,z),(b[:,::-1],z[:,::-1])]:
        B0=bx.ravel();Z=zx.ravel();likesB.append(PS[rw,:,B0]);likesR.append(RS[rw,:,B0,Z]);products.append((p[rw,B0]*r[rw,B0,Z]).reshape(n,2).prod(1))
    posterior=np.ones(n) if linked else products[0]/(products[0]+products[1]);assert np.isfinite(posterior).all()
    resp=np.column_stack((posterior,1-posterior))
    for model,phi,weights,LL,keep in [(models[0],cb,wb,likesB,np.ones(N,bool)),(models[1],cr,wr,likesR,non.ravel())]:
        ph=phi.reshape(N,12);ww=weights.reshape(N,3);PH=[];WW=[];PP=[];RR=[]
        for h in range(2):
            val=.5*np.repeat(resp[:,h],2);mask=(val>0)&keep
            if mask.any():PH.append(ph[mask]);WW.append(ww[mask]);PP.append(LL[h][mask]);RR.append(val[mask])
        if PH:model.observe(np.concatenate(PH),np.concatenate(WW),np.concatenate(PP),np.concatenate(RR))
    return posterior
def local(c,p,r,b,z):
    pr=np.einsum('nsb,nsbz->nsz',p,r);bp=b[:,0]!=b[:,1];zp=z[:,0]!=z[:,1];db=((p[:,0]-p[:,1])**2).sum(-1);dr=((pr[:,0]-pr[:,1])**2).sum(-1)
    for name,ma,sign in [('keep',bp&~zp,1),('repair',zp&~bp,-1)]:
        c[name+'_n']+=int(ma.sum());c[name+'_ok']+=int(np.sum(ma&(sign*(db-dr)>1e-12)));c[name+'_tie']+=int(np.sum(ma&(abs(db-dr)<=1e-12)))
def source(task):
    i,orig,r,trans,snap,cfg,nwaves=task;B.setup_cpu();torch.set_num_threads(1);d=r/str(i);d.mkdir();p=orig/str(i);gates={(k,u):[Weight(cfg['gate_lr']),Weight(cfg['gate_lr'])] for k in K for u in ('bound','bag')};cost=Counter();stats=defaultdict(Counter);scores0=defaultdict(Counter);comp=defaultdict(Counter);fore=defaultdict(Counter);loc=defaultdict(Counter);native=None
    for j in range(nwaves):
        ds=p/f'{j:03}_practice';req=read(ds/'tickets_before_terminals.json')
        with np.load(ds/'forecasts_before.npz') as F,np.load(ds/'ordinary_before.npz') as O,np.load(ds/'actual.npz') as A:
            for k in K:
                t=k+'_active_';ii=F[t+'ix'];q=np.array([a for a,h in enumerate(ii) if req[h]['arm']=='active'],int)
                if not len(q):continue
                ids=ii[q];R=[req[h] for h in ids];act=np.array([v['a'] for v in R]);ls=np.array([v['l'] for v in R]);non=(act[:,None]!=np.stack((default(O[k+'_t'][ls]),default(F[k+'_t1'][q])),1));cb,cr,ps,rs=[F[t+key][q] for key in ('cb','cr','ps','rs')];raw=A['quad_bits'][ids];b=raw[:,:,0];z=raw[:,:,1];assert np.allclose(gates[k,'bound'][0](cb),F[t+'wb'][q],atol=1e-10) and np.allclose(gates[k,'bound'][1](cr),F[t+'wr'][q],atol=1e-10)
                for mode in ('bound','bag'):gamma=step(gates[k,mode],cb,cr,ps,rs,b,z,non,mode=='bound')
                different=(b[:,0]!=b[:,1])|(z[:,0]!=z[:,1]);cc=stats[k];cc.update(tickets=len(q),different_orders=int(different.sum()),posterior_correct_sum=float(gamma[different].sum()),ambiguous=int((different&(gamma>.25)&(gamma<.75)).sum()))
    frozen=torch.load(p/'frozen.pt',map_location='cpu',weights_only=False);md={k:Learner.from_state(frozen[k+'_active'],cfg) for k in K}
    for k in K:
        for gate,key in zip(gates[k,'bound'],('bw','rw')):assert np.allclose(gate.w,frozen[k+'_active'][key],atol=1e-9)
    for j in range(cfg['blind_panels']):
        base=p/f'{j:03}_blind';dd=d/f'{j:03}';dd.mkdir();O=dat(base/'ordinary_before.npz');F=dat(base/'forecasts_before.npz');req=read(base/'tickets_before_terminals.json');issued={};to=set()
        for k in K:
            t=k+'_';v=k+'_active_';g=O[t+'g'];H=md[k].predict(O[t+'t'],g);ki=F[v+'ix'];idx=np.array([h for h,f in enumerate(ki) if req[f]['arm']=='audit'],int);ii=ki[idx];issued[t+'audit']=ii
            for name in ('bound','bag'):
                bg,rg=gates[k,name];wbb=bg(H['cb']);wrr=rg(H['cr']);p0=np.einsum('ne,neb->nb',wbb,H['ps']);r0=np.einsum('nae,naebz->nabz',wrr,H['rs']);fv=np.einsum('nb,nabz,nbz->na',p0,r0,utility(g));ca=pick(fv,O[t+'allow']);inc=O[t+'a_inc389'];checked=np.where(design(fv,inc,ca,g)@frozen[t+'trust_active']>0,ca,inc)
                if name=='bound':assert np.allclose(fv,O[t+'v_active'],atol=1e-8) and np.array_equal(ca,O[t+'a_active']) and np.array_equal(checked,O[t+'a_checked_active'])
                for key,a in [('raw',ca),('checked',checked)]:
                    issued[t+name+'_'+key]=a
                    for ky,cmd in zip(O[t+'ky'],a):to.update([tuple(map(int,ky))+(-1,),tuple(map(int,ky))+(int(cmd),)])
                _,_,pp,rr=mixed(bg,rg,*[F[v+kk][idx] for kk in ('cb','cr','ps','rs')]);issued[t+name+'_pb']=pp;issued[t+name+'_rz']=rr
        dump(dd/'issued.npz',issued);pool={}
        for f in [base/'native_routes.jsonl.gz',trans/str(i)/f'blind_{j:03}'/'added_native.jsonl.gz',snap/str(i)/f'{j:03}'/'added.jsonl.gz']:
            with gzip.open(f,'rt',encoding='utf8') as h:
                for ky,bb,tr,rc in map(json.loads,h):
                    if tuple(ky) in to:pool[tuple(ky)]=(bb,tr,rc)
        missing=sorted(to-pool.keys());cost.update(reused=len(pool),new_routes=len(missing))
        if missing:
            if native is None:native=Study(i,cfg,r/'runtime')
            ids=allocate(native,cfg,'blind',j)
        with gzip.open(dd/'added.jsonl.gz','xt',encoding='utf8',compresslevel=1) as h:
            for ky in missing:
                assert ky[0] in ids;bb,tr,rc=native.factorial_route(ky[0],ky[1:]);_,t0,r0=pool[ky[:-1]+(-1,)];assert tr[:3]==t0[:3] and tr[3][:2]==t0[3][:2] and rc[:3]==r0[:3];pool[ky]=bb,tr,rc;cost['new_steps']+=len(tr);h.write(json.dumps([ky,bb,tr,rc],separators=(',',':'))+'\n')
        if missing:native.free(dict(ids=ids))
        A=dat(base/'actual.npz');Y={}
        for k in K:
            t=k+'_';ii=issued[t+'audit'];gg=np.array([req[v]['g'] for v in ii]);ab=A['quad_bits'][ii];kb=ab[:,:,0];kr=ab[:,:,1];x=O[t+'ky'];g=O[t+'g'];b=np.array([pool[tuple(q)+(-1,)][0] for q in x])
            for name in ('bound','bag'):
                key=t+name+'_';p0=issued[key+'pb'];r0=issued[key+'rz'];measure(fore[k+'/'+name],p0,r0,gg,kb,kr);local(loc[k+'/'+name],p0,r0,kb,kr)
                for role in ('raw','checked'):
                    cmd=issued[key+role];bits=np.array([pool[tuple(q)+(int(a),)][0] for q,a in zip(x,cmd)]);yy=yof(b,bits,g);scores(scores0[k+'/'+name+'/'+role],cmd,yy);Y[key+role]=yy
            for role in ('raw','checked'):cross(comp[k+'/'+role],issued[t+'bound_'+role],issued[t+'bag_'+role],Y[t+'bound_'+role],Y[t+'bag_'+role])
        dump(dd/'real_effects.npz',Y)
    out=dict(scores=scores0,compares=comp,forecast=fore,local=loc,training=stats,cost=cost);save(d/'summary.json',out);return out
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');w=ap.parse_args().wire;orig=E/('wire1' if w else 'run1');trans=E/('transfer_wire1' if w else 'transfer1');snap=E/('snap_wire2' if w else 'snap2');r=E/('binding_wire1' if w else 'binding1');end=read(orig/'exit.json');assert end['complete'] and read(trans/'exit.json')['complete'] and read(snap/'exit.json')['complete'];cfg=read(orig/'start.json')['cfg'];r.mkdir();(r/'runtime').mkdir();save(r/'start.json',dict(pins=B.pin([Path(__file__),E/'BINDING.md',E/'model390.py',orig/'train_end.json'])));ok=False;tot=Counter();D={k:defaultdict(Counter) for k in ('scores','compares','forecast','local','training')}
    try:
        with ProcessPoolExecutor(max_workers=min(6,len(cfg['sources']))) as ex:
            for item in ex.map(source,[(i,orig,r,trans,snap,cfg,end['waves']) for i in cfg['sources']]):
                tot.update(item['cost'])
                for k,d in D.items():
                    for t,v in item[k].items():d[t].update(v)
        save(r/'summary.json',D);ok=True
    finally:save(r/'exit.json',dict(complete=ok,cost=tot))
if __name__=='__main__':main()
