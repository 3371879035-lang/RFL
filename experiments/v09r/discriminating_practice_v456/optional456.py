from study456 import *
from concurrent.futures import ProcessPoolExecutor
import traceback
BR=['must_self','must_unread','must_direct','can_self','can_unread','can_direct','can_ordinary','can_force_read','can_force_unread']
KEY2=KEY+['B_intent','all_symbols_same','cash_only_positive','voi','cash_only','prior_true_B_est']
base_root=190*10**12
def play(nets,pub,A,B,log):
    s,o=[forecasts(net,pub) for net in nets];bal=504-int(pub['prefix']);old=plan(s,bal,range(6));bu=s['b']
    prime=dict(s,b=max(0.,bu));repair=plan(prime,bal,range(6));ordn=plan(dict(o,b=max(0.,bu)),bal,[0])
    plans=[]
    for name in BR:
        must=name.startswith('must');intent=bool(must or bu>0);K=(old if must else ordn if name=='can_ordinary' else repair)
        P=(o if name=='can_ordinary' else s);want=K['ask'] if 'force' not in name else True
        if name.endswith('direct'):want=False
        q=K['q'] if want and bal>=42 else -1;d=K['d'];pre=K['direct'] if q<0 else K['unread']
        table=K['dec'].copy()
        if 'unread' in name:table[:]=pre
        cash=K['vantage']-K['voi']
        if not must:assert cash<1.e-7
        if q>=0:log('committed_before_any_question',dict(arm=name,q=q,d=d,prior=P['pr'][d],prospective=P['lik'][d,:,q],pre=pre,noms=table,B_will=bool(intent),B_est=bu,info=K['voi'],cash=cash))
        else:log('committed_before_any_question',dict(arm=name,q=-1,pre=pre,B_will=bool(intent),B_est=bu))
        plans.append((name,q,d,pre,table,intent,K,cash))
    rows=[]
    for name,q,d,pre,table,intent,K,cash in plans:
        remain=bal;fee=0;sym=-1;n=pre
        if q>=0:sym,fee=A.pair(111,Q[q]);remain-=fee;n=int(table[sym])
        log('after_paid_evidence',[name,q,pre,n,sym,fee,remain])
        sent=n if remain>=168 else 0;vd,vc=A.verify(sent);dep=sent if vd.sum()>0 else 0;af=int(vc.sum());remain-=af
        bsent=int(intent and remain>=168);bd,bc=B.verify(2 if bsent else 0);bdep=2 if bd.sum()>0 else 0;cf=int(bc.sum());remain-=cf
        assert remain>=0
        row=[d,q,pre,n,sent,dep,fee,af,bsent,bdep,cf,504-remain,sym,int(vd.sum()),int(intent),int(q>=0 and np.unique(K['dec']).size==1),int(q>=0 and cash>1.e-7),K['voi'],cash,bu]
        rows.append(row);log('committed_deployment_before_scoring',[name,row,vd,bd])
    return np.array(rows,'f8')
def shard(args):
    i,win,dd,ck=args;out=Path(dd);torch.set_num_threads(1);W.BASES['consent_field']=base_root
    src=W.Source(i,win,'consent_field',out);nets=loadnets(ck);ct=Counter();seen=set();cs=[];rows=[];raw=out/f'raw_{i}.jsonl.gz'
    with gzip.open(raw,'xt',encoding='utf8',compresslevel=1) as f:
        def log(k,z):f.write(p.enc([k,z])+'\n')
        for s,boards in src.cases(win,12,ct,float('inf')):
            if s['root'] in seen:continue
            log('source',s);pairs,_=p.old.inherited(s,boards,src.stuff,log,ct)
            for ix,(j,line) in enumerate(pairs):
                vv=line[1]
                if not vv['g']:continue
                bun=W.w.open_case(j,s,vv,log,ct)
                if bun is None:continue
                c=W.Case(bun,s,ix,log);old=Arena(c,c.E,0,log);alt=None
                if not cs:
                    assert any(j is b for b in boards);other=next(b for b in boards if b is not j)
                    _,rr=c.E.g.trial(100,[c.first]);E=W.w.Expanded(p.Plant(other,s,vv['F']),s,rr[c.F]);assert E.ps==c.E.ps
                    alt=Arena(c,E,1,log)
                seen.add(c.root);cs.append((old,alt));break
            if len(cs)!=2:continue
            (old,alt),(B,_)=cs;log('stream',[old.c.root,B.c.root])
            for k,A in enumerate((old,alt)):
                pub=context(old,A,B);rawact=play(nets,pub,A,B,log);labs=labels(A,B,True)
                rows.append(dict(roots=np.asarray([A.c.root,B.c.root],'i8'),switch=np.int8(k),prefix=pub['prefix'],acts=rawact,**labs))
            cs=[];Arena.ref.cache_clear()
    file=out/f'data_{i}.npz';np.savez_compressed(file,**({k:np.stack([r[k] for r in rows]) for k in rows[0]} if rows else {}))
    ct['streams']=len(rows)//2
    return dict(i=i,file=file.name,rows=len(rows),data=p.dig(file),raw=p.dig(raw),counts=dict(ct))
def run(out,parent):
    from report456 import join
    out.mkdir();ck=[str(parent/'ck'/(k+'_final.pt')) for k in ('self','ordinary')]
    retain=set()
    for phase in ['train','field']:
        for d in parent.glob(phase+'_[0-9][0-9][0-9]'):
            for f in d.glob('data_*.npz'):
                with np.load(f) as z:
                    if 'roots' in z:retain.update(map(int,z['roots'].ravel()))
    src=['OPTIONAL_CONTINUATION.md','optional456.py','optional_report456.py']
    p.wr(out/'contract.json',dict(after_main=True,base=base_root,windows=8,shards=8,budget=504,
        source={k:p.dig(HERE/k) for k in src},parent_contract=p.dig(parent/'contract.json'),ck={Path(x).name:p.dig(Path(x)) for x in ck}))
    start=time.monotonic();seen=set();stamp(out,'field',started=True)
    try:
        with ProcessPoolExecutor(8) as pool:
            for w0 in range(8):
                d=out/f'field_{w0:03}';(d/'world').mkdir(parents=True)
                rec=list(pool.map(shard,[(i,w0,str(d),ck) for i in range(8)]));z=data(d,rec);ids=set(map(int,z['roots'][::2].ravel()))
                assert len(ids)==len(z['roots']) and not ids.intersection(retain|seen) and np.array_equal(z['roots'][::2],z['roots'][1::2])
                seen|=ids;p.wr(d/'manifest.json',dict(shards=rec));stamp(out,'field',windows=w0+1,streams=len(seen)//2)
        stamp(out,'finished',seconds=time.monotonic()-start,streams=len(seen)//2)
    except BaseException:
        stamp(out,'failed',error=traceback.format_exc());raise
    from optional_report456 import report
    report(out)
if __name__=='__main__':
    import sys
    run(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
