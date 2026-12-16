from slate461 import *
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import shutil,ctypes
ARMS=old.ARMS;COL=old.COL;J=old.J
CERT=('target_q','ordinary_q','would_ask','rival','directional_plan','favoured_rival_on_actual_token','warranted_actual_reversal','some_flip_at_actual_fee')
def program_steps(*sp):return sum(len(v['sub']) for s in sp for v in s.cache.values())
def group(cs,nets,sw,audit,log,ct):
    orig,alt,b=cs;A,B,prefix=spaces(orig,(orig,alt)[sw],b);roots=(A.ar.c.root,B.ar.c.root)
    pair=lru_cache(None)(A.pair);verify=lru_cache(None)(A.verify);bverify=lru_cache(None)(B.verify);N=len(nets);M=len(ARMS)
    cp=np.zeros((N,2,M,3,len(COL)),'i2');prepost=np.zeros((N,2,M,2,4),'f4')
    checks=np.full((N,2,M,3,4),-9,'i1');cert=np.zeros((N,2,len(CERT)),'i2');forecast=np.zeros((N,2,4,NZ),'f4')
    ids=np.zeros((N,2,3),'i2');pginfo=np.zeros((N,2,3,3),'i1');scores=np.zeros((N,2),'f8');partial_q=np.empty((N,2),'i1');pubpart=np.zeros((N,2,2),'i2')
    states=[];allpg=[];tbl=tabread();large={A.rel(x) for x in A.ar.E.ps.values()};log('public_case',[roots,sw,prefix,A.g,B.g])
    for m,net in enumerate(nets):
        bg=max(float(net.predict(B,[B.fixed[1]])['v'][0]),0.);cash=BUD-prefix;d=MenuDesign(net,A,tbl,cash,bg)
        ti,ni,st=d.select();ll=[tuple(A.pgs[i] for i in ix) for ix in (ti,ni)]
        assert ll[0]==tuple(net.propose(A)) and ll[0][0]==ll[1][0] and all(len(set(v))==3 for v in ll)
        ids[m]=[ti,ni];allpg.append(ll);scores[m]=[j['score'] for j in st];partial_q[m]=[j['question'] for j in st]
        sp2=net.predict(A,ll[1][:2]);second=statement(sp2,st[0]['question'],cash,bg,tbl)
        log('before_third',[m,st[0],ll[1][:2],publish(second)])
        for src,sl in enumerate(ll):
            s=net.predict(A,sl);q,j,want,g,direct=policy(s,cash,bg);cards={qq:statement(s,qq,cash,bg,tbl) for qq in {q,j}}
            c=cards[q];a=c['rival'];cert[m,src,:5]=[q,j,want,a,c['supported']]
            forecast[m,src]=np.vstack((c['p'],c['hz'][a]));pginfo[m,src]=np.array([[len(pp),pp not in A.fixed,pp not in large] for pp in sl])
            pubpart[m,src]=[q,j];log('statement_before_any_real_query',[m,src,sl,q,j,want,g,direct,bg,{qq:publish(cc) for qq,cc in cards.items()},(st if src else [])])
            for arm,name in enumerate(ARMS):
                ask=(name in ('one','one_sealed','ordinary') or (name.startswith('adaptive') and want)) and cash>=42
                chosen=(j if name=='ordinary' else q) if ask else 0
                states.append(dict(m=m,src=src,a=arm,s=s,pp=((),*sl),q=chosen,card=cards.get(chosen),inc=0,read=not name.endswith('sealed'),hist=[],used=prefix,bg=bg))
    assert np.array_equal(ids[:,0,0],ids[:,1,0]) and np.all(pubpart[:,:,1]==1)
    for rd in range(3):
        for v in states:
            if rd:v['q']=int(np.argmax(belief(v['s'],v['hist'])[1:]))+1
            v['pre']=belief(v['s'],v['hist']);v['cash']=210 if rd else BUD-prefix
        log('questions_locked',[rd,[v['q'] for v in states]])
        for v in states:
            q=v['q'];fee=0;sy=-1
            if q:
                sy,fee=pair(111+rd,(),v['pp'][q])
                if rd or v['read']:v['hist'].append((q,sy))
            cash=v['cash']-fee;v['sy']=sy;v['fee']=fee;v['used']+=fee;v['cash']=cash
            if rd:v['nom']=best(belief(v['s'],v['hist']),v['inc'])
            else:
                if q:
                    card=v['card'];v['nom']=int(card['tab'][fee,sy] if v['read'] else card['seal'][fee])
                    if v['a']==ARMS.index('one'):
                        a=card['rival'];seal=int(card['seal'][fee]);win=v['nom'];sup=bool(card['support'][a][sy])
                        warr=sup and win==a and win!=seal and card['post'][sy,a]>card['post'][sy,seal]
                        cert[v['m'],v['src'],5:]=[sup,warr,np.any(card['tab'][fee]!=seal)]
                    assert v['nom']==nominate(v['s'],v['hist'],cash,v['bg'])
                else:v['nom']=nominate(v['s'],[],cash,v['bg'])
                prepost[v['m'],v['src'],v['a']]=np.stack([v['pre'],belief(v['s'],v['hist'])])
        log('nominated_before_whole_checks',[rd,[[v['q'],v['fee'],v['sy'],v['nom']] for v in states]])
        for v in states:
            prior=v['inc'];nom=v['nom'];cash=v['cash'];pp=v['pp'];sent=int(nom!=prior and cash>=168);vf=ss=0
            if sent:
                cc,vf=verify(150+4*rd,pp[prior],pp[nom]);ss=int(cc.sum());cash-=vf;checks[v['m'],v['src'],v['a'],rd]=cc
                if ss>0:v['inc']=nom
            v['used']+=vf;at=v['used'];bs=bd=bf=0
            if rd==0 and v['bg']>0 and cash>=168:
                bs=1;cc,bf=bverify(150,(),B.fixed[1]);bd=int(cc.sum()>0);cash-=bf;v['used']+=bf
            assert cash>=0 and v['used']<=BUD+210*rd
            cp[v['m'],v['src'],v['a'],rd]=[v['q'],v['sy'],v['fee'],prior,nom,sent,v['inc'],vf,ss,bs,bd,bf,v['used'],at]
        log('retained',[rd,cp[:,:,:,rd]])
    assert np.array_equal(cp[:,0,4,0,:3],cp[:,1,4,0,:3])
    tasksteps=program_steps(A,B)
    Y=np.full((N,2,4,32),127,'i1');F=Y.copy();by=np.zeros(32,'i1')
    ef=lru_cache(None)(lambda pg:np.array([A.effect(t,pg)-A.effect(t,()) for t in range(320,352)],'i1'))
    fail=lru_cache(None)(lambda pg:np.array([not bool(A.actual(t,pg)['bit']&A.g) for t in range(320,352)],'i1'))
    for m,ll in enumerate(allpg):
        for s,sl in enumerate(ll):
            pp=((),*sl)
            for idx in {0,*map(int,cp[m,s,:,:,J['deployed']].ravel())}:
                Y[m,s,idx]=ef(pp[idx]);F[m,s,idx]=fail(pp[idx])
    if cp[:,:,:,0,J['Bdeployed']].any():by=np.array([B.effect(t,B.fixed[1])-B.effect(t,()) for t in range(320,352)],'i1')
    mark=program_steps(A,B);extra=np.full((N,2,4,3),-1234,'i2')
    if audit:
        # Only here, after all actors have finished and evaluation is isolated: assess all three rivals honestly.
        for m,ll in enumerate(allpg):
            for s,sl in enumerate(ll):
                extra[m,s,0]=[0,0,-1]
                for j,pg in enumerate(sl,1):
                    ck,_=verify(150,(),pg);tok,_=pair(111,(),pg)
                    extra[m,s,j]=[int(ck.sum()),int(ef(pg).sum()),tok]
    end=program_steps(A,B);ct['pre_eval_native_steps']+=tasksteps;ct['routine_assessment_new_steps']+=mark-tasksteps;ct['extra_audit_new_steps']+=end-mark
    ct['all_new_native_program_trajectories']+=len(A.cache)+len(B.cache);ct['audited_settings']+=int(audit)
    log('after_all_actions_only',[Y,F,by,extra])
    for role_,ss in [('A',A),('B',B)]:
        for t,rf in ss.refs.items():log('physical_reference',[role_,t,rf['bit'],rf['steps']])
        for (t,pg),r in ss.cache.items():log('physical_program',[role_,t,pg,r])
    return dict(roots=np.array(roots,'i8'),switch=np.int8(sw),prefix=np.int16(prefix),grammar=np.int32(len(A.pgs)),pginfo=pginfo,
            actions=cp,prepost=prepost,future=Y,fail=F,bfuture=by,slate_ids=ids,cert=cert,forecast=forecast,design_scores=scores,partial_q=partial_q,
            signed_checks=checks,audited=np.int8(audit),external_audit=extra)
def worker(arg):
    i,win,dd,part,limit=arg;out=Path(dd);torch.set_num_threads(1);nets=loadck(str(WEIGHTS));ct=Counter();rs=[];raw=out/f'raw_{i}.jsonl.gz'
    with gzip.open(raw,'xt',encoding='utf8',compresslevel=1) as f:
        def log(k,x):f.write(p.enc([k,x])+'\n')
        for cs in legacy.catalogs(i,win,part,out,limit,float('inf'),log,ct):
            for sw in (0,1):rs.append(group(cs,nets,sw,win%4==0,log,ct))
            w.Arena.ref.cache_clear()
    dest=out/f'data_{i}.npz'
    with dest.open('xb') as f:np.savez_compressed(f,**({k:np.stack([s[k] for s in rs]) for k in rs[0]} if rs else {}))
    return dict(shard=i,rows=len(rs),file=dest.name,sha=p.dig(dest),raw_sha=p.dig(raw),counts=dict(ct))
def run(out,wire=False):
    assert p.dig(WEIGHTS)==SHA==p.rd(TRAIN/'training.json')['final_sha'];out.mkdir();(out/'source').mkdir()
    for nm in ('PROTOCOL.md','base461.py','fit461.py','training_likelihood.json','slate461.py','field461.py'):shutil.copyfile(ROOT461/nm,out/'source'/nm)
    oldroots=set()
    for d in (TRAIN,OLD/'field_16w_20261211'):
        for f in d.glob('w_*/data_*.npz'):
            with np.load(f) as v:
                if v.files:oldroots.update(map(int,v['roots'].ravel()))
    windows,shards=(1,1) if wire else (32,8);part='flow461_field' if wire else 'hyp461_field'
    p.wr(out/'start.json',dict(fixed_checkpt=SHA,likelihood_sha=p.dig(ROOT461/'training_likelihood.json'),windows=windows,shards=shards,per_kind=6,
        shortlist=['unchanged_top3','falsifiable_set'],arms=ARMS,cols=COL,cert_cols=CERT,forecast=['unconditional','lead_better','tie','rival_better'],separate_audit_windows=list(range(0,windows,4)),part=part,base=SETBASE[part],
        src={f.name:p.dig(f) for f in (out/'source').iterdir()},same_task_helpers={nm:p.dig(OLD/nm) for nm in ('shallow460.py','native460.py','field460.py','report460.py')}))
    start=time.monotonic();seen=set();ct=Counter();nt=0
    with ProcessPoolExecutor(max_workers=shards) as pool:
        for win in range(windows):
            fold=out/f'w_{win:03}';(fold/'world').mkdir(parents=True);stamp(out,'blind' if not wire else 'wiring',window=win,settings=nt)
            ms=list(pool.map(worker,[(i,win,str(fold),part,6) for i in range(shards)]))
            for m in ms:
                ct.update(m['counts']);nt+=m['rows']
                if m['rows']:
                    with np.load(fold/m['file']) as z:
                        assert np.array_equal(z['roots'][::2],z['roots'][1::2]) and np.all(z['switch'][::2]==0) and np.all(z['switch'][1::2]==1)
                        rr=list(map(int,z['roots'][::2].ravel()));assert len(set(rr))==len(rr) and not (set(rr)&(seen|oldroots));seen.update(rr)
            p.wr(fold/'index.json',ms)
    p.wr(out/'complete.json',dict(settings=nt,streams=nt//2,unique_A_and_B_roots=len(seen),windows=windows,shards=shards,counts=dict(ct),overlap_previous_train_and_blind=0,seconds=time.monotonic()-start,checkpoint_sha=SHA))
    stamp(out,'complete',settings=nt)
if __name__=='__main__':
    if os.name=='nt':ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:run(Path(sys.argv[1]).resolve(),'--wire' in sys.argv)
    finally:
        if os.name=='nt':ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
