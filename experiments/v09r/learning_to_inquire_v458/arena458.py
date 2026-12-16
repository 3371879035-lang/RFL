"""The allocator gets contexts only; native observations, confirmation and downstream use follow it."""
from credit458 import *
import gzip,time
METHOD=('credit','old','masked','ordinary')
ARM=['direct']+[f+s for f in METHOD for s in ('','_unread')]+['slot_'+f+s for f in (*METHOD,'newplace_oldq','oldplace_newq') for s in ('','_unread')]
KEY=('d','q','pre','nom','sent','deployed','fee','Averify','Bsent','Bdeployed','Bverify','used','symbol','confirm_sum')
def catalogs(i,win,part,out,limit,until,log,ct):
    W.BASES.update(BASES);src=W.Source(i,win,part,out);seen=set();cs=[]
    for s,boards in src.cases(win,limit,ct,until):
        if s['root'] in seen:continue
        log('source',s);pairs,_=p.old.inherited(s,boards,src.stuff,log,ct)
        for ix,(j,line) in enumerate(pairs):
            vv=line[1]
            if not vv['g']:continue
            bun=W.w.open_case(j,s,vv,log,ct)
            if bun is None:continue
            c=W.Case(bun,s,ix,log);old=w.Arena(c,c.E,0,log);alt=None
            if not cs:
                assert any(j is b for b in boards);other=next(b for b in boards if b is not j)
                _,rr=c.E.g.trial(100,[c.first]);E=W.w.Expanded(p.Plant(other,s,vv['F']),s,rr[c.F]);assert E.ps==c.E.ps
                alt=w.Arena(c,E,1,log)
            seen.add(c.root);cs.append((old,alt));break
        if len(cs)==2:
            (old,alt),(B,_)=cs;log('stream',[old.c.root,B.c.root]);yield old,alt,B;cs=[]
    ct['unpaired_tail']=len(cs)
def specs(pkg,typ):
    s=pkg['R']
    if typ in ('credit','masked'):k=pkg['c'][int(typ=='masked')]
    elif typ=='old':k=s
    else:
        s=pkg['O'];k=dict(q=0,v=s['v'],ask=bool(s['v'][0]>1.e-7 and s['balance']>=42))
    q=int(k['q']);return s,q,k['ask'],float(k['v'][q])
def pre(s,q):
    return int(s['seal'][q]) if q>=0 else int(s['direct'])
def lock(log,key,s,q,read):
    d=int(s['D'][q]) if q>=0 else -1;b=pre(s,q)
    if q>=0:
        log('prospective',[key,q,d,b,read,s['pr'][q],s['lk'][q],s['table'][q] if read else [b]*NS])
    else:log('prospective',[key,-1,-1,b,False])
def settle(A,B,s,q,read,log,key):
    bal=s['balance'];b=pre(s,q);nom=b;sy=-1;fee=0
    if q>=0:
        assert bal>=42
        sy,fee=A.pair(111,w.Q[q]);bal-=fee
        if read:nom=int(s['table'][q,sy])
    log('nominated_before_confirmation',[key,q,sy,fee,b,nom])
    sent=nom if bal>=168 else 0;vd,vc=A.verify(sent);cf=int(vc.sum());bal-=cf;dep=sent if vd.sum()>0 else 0
    bs=int(s['bu']>0 and bal>=168);bd,bc=B.verify(2 if bs else 0);bf=int(bc.sum());bal-=bf;bdep=2 if bd.sum()>0 else 0
    assert bal>=0
    log('adopted_before_evaluation',[key,sent,vd,cf,dep,bs,bd,bf,bdep])
    return [int(s['D'][q]) if q>=0 else -1,q,b,nom,sent,dep,fee,cf,bs,bdep,bf,BUD-bal,sy,int(vd.sum())]
def realized(A,B,row,field=False):
    start,n=(320,32) if field else (400,16)
    # Differential against original policy; no assay is needed to know original minus itself is zero.
    a=row[5];b=row[9]
    av=A.bank(start,n,[a])[0].mean() if a else 0.
    bv=B.bank(start,n,[b])[0].mean() if b else 0.
    return float(av+bv)
def training(cs,nets,rng,log,ct):
    old,alt,B=cs;k=int(rng.integers(2));A=(old,alt)[k];pub=w.context(old,A,B)
    pk=plan_all(nets,pub);s,q,want,v=specs(pk,'credit')
    exploratory=bool(rng.integers(2));q=int(rng.integers(6)) if exploratory else q if want else -1
    ownq=specs(pk,'credit')[1] if want else -1
    prop=.5*(q==ownq)+(.5/6 if q>=0 else 0)
    log('training_choice',[A.c.root,k,exploratory,ownq,q,prop,pk['c'][0]['v']])
    for arm,qi,read in [('read',q,True),('sealed',q,False),('direct',-1,False)]:lock(log,arm,s,qi,read)
    runs=[settle(A,B,s,qi,read,log,arm) for arm,qi,read in [('read',q,True),('sealed',q,False),('direct',-1,False)]]
    got=np.array([realized(A,B,t) for t in runs]);log('actual_future_after_adoption',got)
    if q>=0:
        # Only the paid question is expanded for empirical action-credit learning, separate from actor accounting.
        v=[A.verify(a) for a in range(4)];bd,bc=B.verify(2);yb=A.bank(400,16,range(4));by=B.bank(400,16,[2])[0]
        y=lab_targets(np.array([pub['prefix']]),np.array([runs[0][6]]),np.array([[a[0] for a in v]]),np.array([[a[1] for a in v]]),
            bd[None],bc[None],yb[None],by[None],np.array([s['bu']>0]))[0]
        assert np.isclose(y[runs[0][3]]-y[runs[1][3]],got[0]-got[1])
        log('isolated_practice_branches',[q,bd,bc,v[0][0],yb,by,y])
    else:y=np.full(4,np.nan,'f4')
    ct['explore' if exploratory else 'self_chose']+=1;ct['purchased']+=int(q>=0)
    ct['voluntary_asks']+=int(not exploratory and q>=0)
    return dict(**pub,roots=np.array([A.c.root,B.c.root],'i8'),switch=np.int8(k),explore=np.int8(exploratory),
          chosen=np.int8(q),sym=np.int8(runs[0][12]),targets=y.astype('f4'),actual=got,behaviour_probability=np.float32(prop),
          predicted_information=pk['c'][0]['inf'].astype('f4'),runs=np.array(runs,'i2'))
def field_group(group,nets,log,ct):
    valid=len(group)==BATCH;reps=[]
    for k in (0,1):
        As=[case[k] for case in group];Bs=[case[2] for case in group]
        pubs=[w.context(case[0],a,b) for case,a,b in zip(group,As,Bs)]
        pk=[plan_all(nets,z,True) for z in pubs];n=len(group);plans=[];selected={}
        for method in METHOD:
            choices=[specs(a,method) for a in pk];positions=[j for j in range(n) if choices[j][0]['balance']>=42]
            selected[method]=max(positions,key=lambda j:(round(choices[j][3],8),-j)) if positions and valid else -1
        for j in range(n):
            todo=[]
            for nm in ARM:
                slot=nm.startswith('slot_');part=nm[5:] if slot else nm;read=not part.endswith('_unread');part=part.removesuffix('_unread')
                if part=='direct':s=pk[j]['R'];q=-1
                else:
                    loc={'newplace_oldq':'credit','oldplace_newq':'old'}.get(part,part)
                    meth={'newplace_oldq':'old','oldplace_newq':'credit'}.get(part,part)
                    s,q,want,_=specs(pk[j],meth)
                    if not (selected[loc]==j if slot else want):q=-1
                todo.append((s,q,read))
                if valid or not slot:lock(log,[As[j].c.root,k,nm],s,q,read)
            plans.append(todo)
        rows=[]
        for j,(A,B) in enumerate(zip(As,Bs)):
            acts=[];statement=[]
            for nm,(s,q,read) in zip(ARM,plans[j]):
                rr=settle(A,B,s,q,read,log,[A.c.root,k,nm]) if valid or not nm.startswith('slot_') else [-1]*len(KEY)
                acts.append(rr)
                if nm in METHOD:
                    statement.append(np.r_[s['pr'][q],s['lk'][q,:,rr[12]]] if q>=0 else np.zeros(6))
            rows.append(dict(acts=np.array(acts,'i2'),evidence=np.array(statement,'f4'),roots=np.array([A.c.root,B.c.root],'i8'),
                table6=pk[j]['R']['table'].astype('i1'),seal6=pk[j]['R']['seal'].astype('i1'),wantB=np.int8(pk[j]['R']['bu']>0),
                direction6=pk[j]['R']['D'].astype('i1'),
                switch=np.int8(k),prefix=pubs[j]['prefix'],queue=np.int64(As[0].c.root),full_queue=np.int8(valid),
                est=np.stack([pk[j]['c'][0]['v'],pk[j]['R']['v'],pk[j]['c'][1]['v']]).astype('f4')))
        # No branch grades at the moment of selecting queue position, question, answer or programme.
        for j,(A,B) in enumerate(zip(As,Bs)):rows[j].update(w.labels(A,B,True))
        reps.append(rows)
    return [r for both in zip(*reps) for r in both]
def worker(args):
    part,i,win,dd,ck,limit,until=args;out=Path(dd);torch.set_num_threads(1);nets=load(ck);ct=Counter();rs=[];pending=[]
    rng=np.random.default_rng(SEED+win*31013+i*271+int('wiring' in dd)*71071);isfield=part.endswith('field')
    raw=out/f'raw_{i}.jsonl.gz'
    with gzip.open(raw,'xt',encoding='utf8',compresslevel=1) as f:
        def log(k,v):f.write(p.enc([k,v])+'\n')
        for cs in catalogs(i,win,part,out,limit,until,log,ct):
            if isfield:
                pending.append(cs)
                if len(pending)==BATCH:
                    rs.extend(field_group(pending,nets,log,ct));pending=[];w.Arena.ref.cache_clear()
            else:rs.append(training(cs,nets,rng,log,ct));w.Arena.ref.cache_clear()
        if isfield and pending:rs.extend(field_group(pending,nets,log,ct));w.Arena.ref.cache_clear()
    dest=out/f'data_{i}.npz';np.savez_compressed(dest,**({k:np.stack([v[k] for v in rs]) for k in rs[0]} if rs else {}))
    ct['streams']=len(rs)//(2 if isfield else 1)
    return dict(i=i,file=dest.name,data=p.dig(dest),raw=p.dig(raw),rows=len(rs),counts=dict(ct))
