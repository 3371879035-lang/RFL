"""A native paired field trial. Commit public predictors, pay, nominate, verify, then open independent futures."""
from model459 import *
import shutil,ctypes
from concurrent.futures import ProcessPoolExecutor
ARM=('read','sealed','fixed_trust');REF=('old458','ordinary')
COL=('q','fee','nominated','sent','adopted','Bsent','Badopted','Averify','Bverify','steps','checksum')
W.BASES[PART]=ROOT
def acquired(A,q):
    if q<0:return -1,0,None
    sym,fee=A.pair(111,w.Q[q]);f=np.stack([compact(A.native(111,a)) for a in w.Q[q]])
    return sym,int(fee),f
def finish(A,B,bal,bvalue,q,fee,n):
    remain=bal-fee;s=int(n) if remain>=168 else 0;v,vc=A.verify(s);af=int(vc.sum());a=s if v.sum()>0 else 0
    bs=int(bvalue>0 and remain-af>=168);bv,bc=B.verify(2*bs);bb=2*int(bv.sum()>0);bf=int(bc.sum())
    used=BUD-remain+af+bf
    assert 0<=used<=BUD
    return [q,fee,n,s,a,bs,bb,af,bf,used,int(v.sum())]

@torch.inference_mode()
def case(A0,A,B,nets,alloc,log):
    pub=w.context(A0,A,B);hist=np.stack([compact(A0.native(101,i)) for i in (0,1)]);now=compact(A.native(109,0))
    cfg=old.plan_all(alloc,pub,True);P,top,want,_=old.specs(cfg,'credit');O,oq,owant,_=old.specs(cfg,'ordinary')
    bal=P['balance'];assert O['bu']==P['bu'];q=top if bal>=42 else -1;otherq=oq if bal>=42 else -1
    aq=[top if want else -1,q];bq=[oq if owant else -1,otherq];K=len(nets);M=len(nets[0])
    key=[A.c.root,A.lab];pre=[];noms=np.zeros((K,M,3),'i2');trust=np.full((K,M,3),np.nan,'f4');losses=np.full((K,M,2),np.nan,'f4')
    if q>=0:
        comp=context_features({k:np.array([v]) for k,v in pub.items()})
        x=feat(comp,np.array([pub['prefix']]),hist[None],now[None],np.array([q]))
        for k,group in enumerate(nets):
            row=[]
            for j,net in enumerate(group):
                a=net.before(x);row.append(a);nom=int(values(a['prior']).argmax(1)[0]);noms[k,j,1]=nom
                log('committed_forecasts',[key,k,j,q,nom,a['pr'][0].numpy(),a['forecast'][0].numpy(),a['imp'][0].numpy(),a['tau'].item()])
            pre.append(row)
    # Commit all elections, ordinary as well, before paying. Mid and final checkpoints frozen before all fields.
    log('purchase_decisions',[key,aq,bq,P['direct'],O['direct'],[int(P['seal'][q]),P['table'][q]] if q>=0 else None,
                               [int(O['seal'][otherq]),O['table'][otherq]] if otherq>=0 else None])
    sy,fee,tr=acquired(A,q);osy,ofee,_=acquired(A,otherq) if otherq!=q else (sy,fee,tr)
    starts_equal=int(A.native(111,w.Q[q][0])['tr'][0][0]==A.native(111,w.Q[q][1])['tr'][0][0]) if q>=0 else -1
    post=[]
    if q>=0:
        for k,group in enumerate(nets):
            row=[]
            for j,net in enumerate(group):
                a=pre[k][j];r=net.read(a,m.T(tr[None]),m.I([sy]));row.append(r)
                noms[k,j,0]=int(values(r['read']).argmax(1)[0]);noms[k,j,2]=int(values(r['locked']).argmax(1)[0])
                trust[k,j]=[a['pr'][0,0].item(),r['post'][0,0].item(),float(r['mis'][0,0]-r['mis'][0,1])]
            post.append(row)
    cols=len(COL);full=np.zeros((2,K,M,3,cols),'i2');rr=np.zeros((2,2,2,cols),'i2')
    # No verification inside this nomination stage.
    all_ref_nom=np.zeros((2,2,2),'i2')
    for s in range(2):
        for j,(policy,qi,sym) in enumerate(((P,aq[s],sy),(O,bq[s],osy))):
            all_ref_nom[s,j]=[int(policy['table'][qi,sym]),int(policy['seal'][qi])] if qi>=0 else [policy['direct']]*2
    log('nominated_before_any_confirmation',[key,q,sy,fee,noms,otherq,osy,ofee,all_ref_nom])
    cash=P['balance'];bvalue=P['bu']
    for s in range(2):
        for k in range(K):
            for j in range(M):
                for h in range(3):
                    qi=aq[s];nom=int(noms[k,j,h]) if qi>=0 else P['direct']
                    full[s,k,j,h]=finish(A,B,cash,bvalue,qi,fee if qi>=0 else 0,nom)
        for j,(qi,pay) in enumerate(((aq[s],fee),(bq[s],ofee))):
            for h in range(2):rr[s,j,h]=finish(A,B,cash,bvalue,qi,pay if qi>=0 else 0,int(all_ref_nom[s,j,h]))
    log('deployed_before_followup',[key,full,rr])
    # An audit-only future and an independent repeat of the same question, never fed to these actors.
    naive=np.full(2,np.nan,'f4')
    if q>=0:
        nxt=np.stack([compact(A.native(112,a)) for a in w.Q[q]]);observed=m.T(nxt[1]-nxt[0]);scale=nets[0][0].scale
        naive[:]=[(observed/scale).square().mean().item(),((m.T(tr[1]-tr[0])-observed)/scale).square().mean().item()]
        for k,group in enumerate(nets):
            for j,net in enumerate(group):
                a=pre[k][j];r=post[k][j];fd=a['forecast'][0,:,1]-a['forecast'][0,:,0]
                for t,ww in enumerate((a['pr'],r['post'])):
                    losses[k,j,t]=((((ww[0,:,None]*fd).sum(0)-observed)/net.scale).square().mean()).item()
    v=[A.verify(a) for a in range(4)];bv,bc=B.verify(2)
    return dict(roots=np.asarray([A.c.root,B.c.root],'i8'),switch=np.int8(A.lab),prefix=np.int16(pub['prefix']),wantB=np.int8(bvalue>0),
        act=full,ref=rr,wt=trust,predloss=losses,naive=naive,sy=np.int16(sy),same_initial_obs=np.int8(starts_equal),oldtab=P['table'][q].astype('i1') if q>=0 else np.zeros(40,'i1'),
        vd=np.stack([x[0] for x in v]),vfee=np.stack([x[1] for x in v]),bv=bv,bc=bc,yb=A.bank(320,32,range(4)),by=B.bank(320,32,[2])[0])
def worker(arg):
    od,i,win,out=arg;od=Path(od);out=Path(out);torch.set_num_threads(1);W.BASES[PART]=ROOT
    ns=[load(out/'ck'/s) for s in ('middle.pt','final.pt')];alloc=old.load(ALLOC);ct=Counter();rows=[]
    raw=od/f'raw_{i}.jsonl.gz'
    with gzip.open(raw,'xt',encoding='utf8',compresslevel=1) as f:
        def log(k,r):f.write(p.enc([k,r])+'\n')
        for olda,alt,B in old.catalogs(i,win,PART,od,12,float('inf'),log,ct):
            for A in (olda,alt):rows.append(case(olda,A,B,ns,alloc,log))
            w.Arena.ref.cache_clear()
    dest=od/f'data_{i}.npz';np.savez_compressed(dest,**({k:np.stack([r[k] for r in rows]) for k in rows[0]} if rows else {}))
    return dict(i=i,rows=len(rows),file=dest.name,raw=p.dig(raw),data=p.dig(dest),counts=dict(ct))
def run(out):
    tr=p.rd(out/'training.json')
    for v,h in tr['checks'].items():assert p.dig(out/'ck'/v)==h
    assert p.dig(ALLOC)==tr['frozen_allocator']
    for name in ('field459.py','report459.py','PREDICTION_AUDIT.md'):shutil.copyfile(HERE/name,out/'source'/name)
    W.BASES[PART]=ROOT
    p.wr(out/'field_contract.json',dict(windows=16,shards=8,arrival_cap=12,root_domain=ROOT,actions=list(COL),paths=ARM,old=REF,
                 model_order=[[s,m] for s in SEEDS for m in MODES],checkpoints=['middle','final'],scope=['self','all_affordable'],field_sums='sum over 32 independent paired ordinary applications'))
    start=time.monotonic();count=0;seen=set()
    with np.load(out/'train_cache.npz') as z:training_ids=set(map(int,z['roots'].ravel()))
    import ctypes
    if os.name=='nt':ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        with ProcessPoolExecutor(8) as pool:
            for win in range(16):
                od=out/f'field_{win:03}';(od/'world').mkdir(parents=True)
                shards=list(pool.map(worker,[(str(od),i,win,str(out)) for i in range(8)]))
                for rec in shards:
                    if not rec['rows']:continue
                    with np.load(od/rec['file']) as f:
                        rs=f['roots'];assert np.array_equal(rs[::2],rs[1::2]) and (f['switch'][::2]==0).all() and (f['switch'][1::2]==1).all()
                        ids=set(map(int,rs[::2].ravel()));assert len(ids)==len(rs) and not (ids&training_ids or ids&seen);seen|=ids
                        count+=len(rs)
                p.wr(od/'manifest.json',dict(shards=shards));stamp(out,'field',windows=win+1,planned=16,settings=count)
        p.wr(out/'field_done.json',dict(windows=16,settings=count,streams=count//2,seconds=time.monotonic()-start))
    finally:
        if os.name=='nt':ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
    from report459 import summarize
    summarize(out)
    stamp(out,'finished',settings=count)
if __name__=='__main__':run(Path(sys.argv[1]).resolve())
