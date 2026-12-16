from shallow460 import *
def training(cs,nets,rng,log,ct):
    old,alt,b=cs;k=int(rng.integers(2));sa,sb,pre=spaces(old,(old,alt)[k],b)
    rand=int(rng.integers(2));j=int(rng.integers(len(nets)))
    auto=[sa.pgs[i] for i in rng.choice(len(sa.pgs),3,False)] if rand else nets[j].propose(sa)
    root=[sa.ar.c.root,sb.ar.c.root];rs=[]
    log('train_proposals_before_practice',[root,k,pre,rand,j,len(sa.pgs),sa.fixed,auto])
    for src,pp in enumerate((sa.fixed,auto)):
        sym=np.zeros((3,3),'i1');ph=np.empty((3,3,2,PD),'f4');qpr=np.empty((3,3),'i2')
        ve=[];vp=[];ft=[]
        for a,pg in enumerate(pp):
            for it,t in enumerate(range(111,114)):
                sym[it,a],qpr[it,a]=sa.pair(t,(),pg);ph[it,a]=[compact(sa.actual(t,())),compact(sa.actual(t,pg))]
            ck,fee=sa.verify(150,(),pg);ve.append(ck);vp.append(fee)
            ft.append([sa.effect(t,pg)-sa.effect(t,()) for t in range(400,416)])
        rs.append(dict(h=sa.h,x=np.stack([sa.features(pg) for pg in pp]),probe=sym,ph=ph,qprice=qpr,
            checks=np.array(ve,'i1'),vprice=np.array(vp,'i2'),future=np.array(ft,'i1'),roots=np.array(root,'i8'),
            switch=np.int8(k),source=np.int8(src),explore=np.int8(rand),grammar=np.int32(len(sa.pgs)),
            novel=np.array([pg not in sa.fixed for pg in pp],'i1')))
        log('train_real_branches',[src,sym,qpr,ve,vp,ft])
    for (t,pg),v in sa.cache.items():log('train_native',[root[0],k,t,pg,v])
    ct['physical_program_trajectories']+=len(sa.cache);ct['ref_episodes']+=len(sa.refs)
    ct['native_program_steps']+=sum(len(r['sub']) for r in sa.cache.values());ct['training_streams']+=1
    return rs
def worker(args):
    i,win,dd,ck,limit,until,part=args;out=Path(dd);torch.set_num_threads(1);ct=Counter();rs=[]
    rng=np.random.default_rng(260460+10093*win+i*79);nets=loadck(ck);raw=out/f'raw_{i}.jsonl.gz'
    with gzip.open(raw,'xt',encoding='utf8',compresslevel=1) as f:
        def log(k,x):f.write(p.enc([k,x])+'\n')
        for cs in legacy.catalogs(i,win,part,out,limit,until,log,ct):
            rs.extend(training(cs,nets,rng,log,ct));w.Arena.ref.cache_clear()
    dest=out/f'data_{i}.npz'
    with dest.open('xb') as f:np.savez_compressed(f,**({k:np.stack([s[k] for s in rs]) for k in rs[0]} if rs else {}))
    return dict(shard=i,rows=len(rs),file=dest.name,sha=p.dig(dest),raw_sha=p.dig(raw),counts=dict(ct))
