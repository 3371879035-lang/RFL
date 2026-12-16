from shallow460 import *
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import shutil,ctypes
ARMS=('adaptive','adaptive_sealed','one','one_sealed','ordinary','direct')
COL=('q','token','probe_fee','inc_before','nom','sent','deployed','verify_fee','check_sum','Bsent','Bdeployed','Bfee','total_used','A_decided_at')
J={v:i for i,v in enumerate(COL)}
def group(cs,nets,sw,log,ct):
    old,alt,b=cs;A,B,prefix=spaces(old,(old,alt)[sw],b);roots=(A.ar.c.root,B.ar.c.root)
    pair=lru_cache(None)(A.pair);verify=lru_cache(None)(A.verify);bv=lru_cache(None)(B.verify)
    n=len(nets);cp=np.zeros((n,2,len(ARMS),3,len(COL)),dtype='i2');states=[];allpg=[];pst={}
    pginfo=np.zeros((n,2,3,3),'i1');prepost=np.zeros((n,2,len(ARMS),2,4),'f4')
    firststat=np.zeros((n,2,8),'f4');kh=len(A.pgs);large={A.rel(pg) for pg in A.ar.E.ps.values()}
    log('roots_prefix_and_roles',[roots,sw,prefix,A.g,B.g])
    for m,net in enumerate(nets):
        bg=float(net.predict(B,[B.fixed[1]])['v'][0]);bg=max(bg,0)
        ll=[tuple(A.fixed),tuple(net.propose(A))];allpg.append(ll)
        for src,sl in enumerate(ll):
            s=net.predict(A,sl);q,ordinary,want,g,direct=policy(s,BUD-prefix,bg)
            firststat[m,src]=[q,ordinary,want,*g,np.max(s['v']),bg]
            pginfo[m,src]=np.array([[len(prog),prog not in A.fixed,prog not in large] for prog in sl])
            log('before_any_practice',[m,src,sl,A.h,s['v'],q,ordinary,want,g,direct,s['pz'],s['adj'],s['scales'],s['cost'],bg])
            for arm,name in enumerate(ARMS):
                ask=(name in ('one','one_sealed','ordinary') or (name.startswith('adaptive') and want)) and BUD-prefix>=42
                z=dict(m=m,src=src,arm=arm,s=s,pp=((),*sl),q=(ordinary if name=='ordinary' else q) if ask else 0,inc=0,
                     read=not name.endswith('sealed'),hist=[],used=prefix,bg=bg)
                states.append(z)
    for round_ in range(3):
        # Lock ALL actors' chosen questions for this round before giving any of them the real observation.
        for z in states:
            h=z['hist'];s=z['s']
            if round_:
                pre=belief(s,h);z['q']=int(np.argmax(pre[1:]))+1
            z['pre']=belief(s,h);z['start']=z['used'];z['cash']=(BUD-prefix if round_==0 else 210)
        log('round_questions_locked',[round_,[z['q'] for z in states]])
        for z in states:
            q=z['q'];pp=z['pp'];s=z['s'];h=z['hist'];fee=0;sy=-1
            if q:
                sy,fee=pair(111+round_,(),pp[q])
                if round_ or z['read']:h.append((q,sy))
            cash=z['cash']-fee;z['nom']=nominate(s,h,cash,z['bg']) if round_==0 else best(belief(s,h),z['inc'])
            z['cash']=cash;z['used']+=fee;z['fee']=fee;z['sy']=sy
            if round_==0:prepost[z['m'],z['src'],z['arm']]=np.stack((z['pre'],belief(s,h)))
        log('round_preverification',[round_,[[z['q'],z['sy'],z['fee'],z['nom']] for z in states]])
        for z in states:
            prior=z['inc'];nom=z['nom'];pp=z['pp'];cash=z['cash'];sent=int(nom!=prior and cash>=168);vf=ss=0
            if sent:
                ck,vf=verify(150+4*round_,pp[prior],pp[nom]);ss=int(ck.sum());cash-=vf
                if ss>0:z['inc']=nom
            z['used']+=vf;tc=z['used'];bs=bd=bf=0
            if round_==0 and z['bg']>0 and cash>=168:
                bs=1;cd,bf=bv(150,(),B.fixed[1]);bd=int(cd.sum()>0);cash-=bf;z['used']+=bf
            assert cash>=0 and z['used']<=BUD+round_*210
            cp[z['m'],z['src'],z['arm'],round_]=[z['q'],z['sy'],z['fee'],prior,nom,sent,z['inc'],vf,ss,bs,bd,bf,z['used'],tc]
        log('round_adopted_before_next_round',[round_,cp[:,:,:,round_]])
    # Never evaluate or expose the ordinary future during the purchases, nominations or verification above.
    outY=np.full((n,2,4,32),127,'i1');outF=outY.copy();bdp=cp[:,:,:,0,J['Bdeployed']];by=np.zeros(32,'i1')
    ef=lru_cache(None)(lambda pg:np.array([A.effect(t,pg)-A.effect(t,()) for t in range(320,352)],'i1'))
    fl=lru_cache(None)(lambda pg:np.array([not bool(A.actual(t,pg)['bit']&A.g) for t in range(320,352)],'i1'))
    for m,slates in enumerate(allpg):
        for src,sl in enumerate(slates):
            pp=((),*sl)
            for a in {0,*map(int,cp[m,src,:,:,J['deployed']].ravel())}:
                outY[m,src,a]=ef(pp[a]);outF[m,src,a]=fl(pp[a])
    if bdp.any():
        by=np.array([B.effect(t,B.fixed[1])-B.effect(t,()) for t in range(320,352)],'i1')
    log('ordinary_after_all_decisions',[outY,outF,by])
    for name,sp in [('A',A),('B',B)]:
        for t,rf in sp.refs.items():log('real_reference',[name,roots,sw,t,rf['bit'],rf['steps']])
        for (t,pg),v in sp.cache.items():log('native',[name,roots,sw,t,pg,v])
        ct['unique_program_trajectories_in_setting']+=len(sp.cache);ct['reference_trajectories_in_setting']+=len(sp.refs)
        ct['native_program_steps']+=sum(len(v['sub']) for v in sp.cache.values())
    ct['tested_settings']+=1
    return dict(roots=np.array(roots,'i8'),switch=np.int8(sw),prefix=np.int16(prefix),grammar=np.int32(kh),
        actions=cp,pginfo=pginfo,firststat=firststat,prepost=prepost,future=outY,fail=outF,bfuture=by)
def field_worker(args):
    i,win,dd,ck,part,limit=args;out=Path(dd);torch.set_num_threads(1);nets=loadck(ck);raw=out/f'raw_{i}.jsonl.gz';ct=Counter();rs=[]
    with gzip.open(raw,'xt',encoding='utf8',compresslevel=1) as f:
        def log(k,x):f.write(p.enc([k,x])+'\n')
        for cs in legacy.catalogs(i,win,part,out,limit,float('inf'),log,ct):
            for sw in (0,1):rs.append(group(cs,nets,sw,log,ct))
            w.Arena.ref.cache_clear()
    dest=out/f'data_{i}.npz'
    with dest.open('xb') as f:np.savez_compressed(f,**({k:np.stack([s[k] for s in rs]) for k in rs[0]} if rs else {}))
    return dict(shard=i,rows=len(rs),file=dest.name,sha=p.dig(dest),raw_sha=p.dig(raw),counts=dict(ct))
def field(train,out):
    import json
    cfg=p.rd(train/'training.json');ck=train/'ck'/'final.pt';assert p.dig(ck)==cfg['final_sha']
    out.mkdir();(out/'source').mkdir()
    for nm in ['PROTOCOL.md','native460.py','shallow460.py','field460.py','report460.py']:shutil.copyfile(HERE/nm,out/'source'/nm)
    oldroots=set()
    for f in train.glob('w_*/data_*.npz'):
        with np.load(f) as z:
            if z.files:oldroots.update(map(int,z['roots'].ravel()))
    p.wr(out/'start.json',dict(part='sh460_field',windows=16,shards=8,per_shard_per_native_task_type=6,per_shard_total_arrival_cap=12,
        fixed_checkpt=p.dig(ck),arms=ARMS,cols=COL,modes=MODES,seeds=SEEDS,source={f.name:p.dig(f) for f in (out/'source').iterdir()}))
    nt=0;count=Counter();start=time.monotonic();seen=set()
    with ProcessPoolExecutor(max_workers=8) as pool:
        for win in range(16):
            fold=out/f'w_{win:03}';(fold/'world').mkdir(parents=True);stamp(out,'blind',window=win,settings=nt)
            ms=list(pool.map(field_worker,[(i,win,str(fold),str(ck),'sh460_field',6) for i in range(8)]))
            for m in ms:
                nt+=m['rows'];count.update(m['counts'])
                if not m['rows']:continue
                with np.load(fold/m['file']) as r:
                    assert np.array_equal(r['roots'][::2],r['roots'][1::2]) and np.all(r['switch'][::2]==0) and np.all(r['switch'][1::2]==1)
                    ids=list(map(int,r['roots'][::2].ravel()));assert len(set(ids))==len(ids) and not(seen&set(ids) or oldroots&set(ids));seen.update(ids)
            p.wr(fold/'index.json',ms)
    p.wr(out/'complete.json',dict(windows=16,shards=8,settings=nt,A_streams=nt//2,unique_A_and_B_roots=len(seen),train_overlap=0,
        times_seconds=time.monotonic()-start,counts=dict(count),checkpoint_sha=p.dig(ck)))
    stamp(out,'field_complete',settings=nt)
if __name__=='__main__':
    if os.name=='nt':ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:field(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
    finally:
        if os.name=='nt':ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
