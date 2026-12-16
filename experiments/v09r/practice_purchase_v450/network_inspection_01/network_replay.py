"""Forward-only policy inspection and supported counterfactual replay from signed native receipts."""
from pathlib import Path
import sys, json, gzip, hashlib, collections, time, argparse
O=Path(__file__).resolve().parent; W=O.parent; sys.path.insert(0,str(W))
from practice450 import Agent, ValueNet, Quote, np, torch, tf, BUD, TESTS, CHECKS, S, M, dy, process, price, dig, enc
from arena449 import unpack
RUN=W/'run_14h_20261210'; FIELD=W/'blind_completion_01'; MODEL=RUN/'checkpoints/final.pt'
TARGET='self_h14';OLD='no_extra';ORD='ordinary_h14'
def rd(p):return json.loads(p.read_bytes())
def snap(path,width=None):
    c=torch.load(path,map_location='cpu',weights_only=True);m=ValueNet(c['width']);m.load_state_dict(c['model']);m.eval()
    assert width is None or width==m.width
    return m,c
def read_weights():
    t=rd(RUN/'training.json');contract=rd(RUN/'contract.json')
    for k,h in contract['code'].items(): assert dig(W/k)==h
    for k,h in contract['start_model'].items(): assert dig(Path(contract['engine'])/k)==h
    assert dig(MODEL)==t['model_hash']
    base=Agent('learned');final,ck=snap(MODEL)
    oldp=RUN/'checkpoints'/('w%04d.pt'%(t['waves']-1));b=rd(RUN/'waves'/oldp.stem[1:]/'wave.json')
    assert dig(oldp)==b['model_hash'];late,cl=snap(oldp,final.width)
    ar={};s0=0.
    for k,v in ck['model'].items():
        dd=(v-cl['model'][k]).norm().item();s0+=dd**2
        ar[k]=dict(shape=list(v.shape),parameters=v.numel(),norm=float(v.norm()),finite=bool(torch.isfinite(v).all()),shift_since_last_fresh_wave=dd)
    opt_steps=collections.Counter(int(v['step']) for v in ck['optimizer']['state'].values())
    assert ck['steps']==t['steps'] and list(opt_steps)==[t['steps']]
    inv=dict(sha256=dig(MODEL),total_steps=t['steps'],snapshot_steps=cl['steps'],input=final.width,
             original_context_width=len(base.bank['mx']),action_features=base.net.f[0].in_features-56,
             new_parameters=sum(x.numel() for x in final.parameters()),frozen_forecast_parameters=sum(x.numel() for x in base.net.parameters()),
             weights=ar,adam_steps=dict(opt_steps),last_replay_l2=s0**.5,optimizer_lr=ck['optimizer']['param_groups'][0]['lr'],
             activations='Linear(279,96),LayerNorm(96),SiLU,Linear(96,56),SiLU,Linear(56,5)')
    return base,final,late,inv
@torch.inference_mode()
def decode(q,head,pre_tail=None,calibration=False):
    raw=head(tf(q.ft));p=raw[:,:3].softmax(-1);m=raw[:,3:].sigmoid()*2
    gain=(p[:,2]*m[:,1]-p[:,0]*m[:,0]).numpy()
    ix=np.flatnonzero(q.legal);a=int(ix[gain[ix].argmax()]);g=float(gain[a])
    out=dict(pick=(a if g>0 else -1),best=a,score=g)
    if calibration:
        v=raw.double();pd=v[:,:3].softmax(-1);md=v[:,3:].sigmoid()*2
        double=(pd[:,2]*md[:,1]-pd[:,0]*md[:,0]).numpy();ax=int(ix[double[ix].argmax()])
        half=head.gain(q.ft.astype('f2').astype('f4'));ah=int(ix[half[ix].argmax()])
        pre=pre_tail.gain(q.ft);at=int(ix[pre[ix].argmax()])
        out.update(P=p[a].numpy().tolist(),amp=m[a].numpy().tolist(),positive_term=float(p[a,2]*m[a,1]),
                   negative_term=float(p[a,0]*m[a,0]),median=float(np.median(gain[ix])),mean=float(gain[ix].mean()),
                   runner_up=float(np.sort(gain[ix])[-2]),legal=len(ix),positive=int(sum(gain[ix]>0)),
                   lead=q.lead,lead_score=float(gain[q.lead]),next_nom=q.nom,
                   double_pick=ax if double[ax]>0 else -1,half_input_pick=ah if half[ah]>0 else -1,
                   pre_tail_pick=at if pre[at]>0 else -1)
    return out
def qstate(ctx,st):H,x,A=ctx;return Quote(H,x,A,st,TESTS)
def stream(f):
    active=False
    for ln in f:
        if ln.startswith(b'["source",{'):
            src=json.loads(ln)[1]
        elif ln.startswith(b'["public",['):
            assert not active
            raw=dict(src=src,public=json.loads(ln)[1],receipts={},reads=[],choices=[],seals={},apps=[])
            active=True
        elif not active:continue
        elif ln.startswith(b'["receipt",'):
            t,q,p=json.loads(ln)[1];raw['receipts'][t,q]=p
        elif ln.startswith(b'["read",["self_h14"'):raw['reads'].append(json.loads(ln)[1])
        elif ln.startswith(b'["choose",["self_h14"'):raw['choices'].append(json.loads(ln)[1])
        elif ln.startswith((b'["seal",["self_h14"',b'["seal",["no_extra"',b'["seal",["ordinary_h14"')):
            k,n,a,c0,c,ds=json.loads(ln)[1];raw['seals'][k]=dict(n=n,a=a,b=c,pre_cost=c0,ds=ds)
        elif ln.startswith(b'["apply",'):
            n,p=json.loads(ln)[1];assert n==270+len(raw['apps']);raw['apps'].append(p)
        elif ln.startswith(b'["end_case",'):
            assert len(raw['apps'])==32; yield raw;active=False
    assert not active
def inspect(r,base,head,late,win,sh):
    src=r['src'];b,F,X,A,legal=r['public'];nroot=src['root']
    X=np.asarray(X,'f4');A=np.asarray(A,'f4');legal=np.asarray(legal,bool);H=base.begin(X,A,F,legal)
    ctx=(H,(X-base.bank['mx'])/base.bank['sx'],A);events={}
    def receipt(t,q):
        if (t,q) not in r['receipts']:return None
        if (t,q) not in events:
            ref,contr=unpack(r['receipts'][t,q]);d=dy(ref,contr,src['g'],F,q);c=price(ref,contr,F,q)
            events[t,q]=(int(d),int(c),H.symbol(process(contr[F],contr[q],src['r']),d))
        return events[t,q]
    values={}
    for i,pack in enumerate(r['apps']):
        rf,cr=unpack(pack)
        if i:assert set(values)==set(cr)
        for a in cr:values.setdefault(a,[]).append(dy(rf,cr,src['g'],F,a))
    y={a:float(np.mean(x)) for a,x in values.items()}
    def actual_end(st):
        v,c,seq=st;n=int(H.utility(v,c,legal)[1][0]);ds=[];c0=c
        if n!=F:
            for j in range(CHECKS):
                if j and not H.gate(v,n,c,sum(ds),CHECKS-j):break
                got=receipt(130+j,n)
                if got is None:return dict(n=n,missing=f'confirmation_{j}',ds=ds)
                d,fee,sym=got;ds.append(d);c+=fee;v=H.update(v,n,sym,'full')
        a=n if sum(ds)>0 else F
        result=dict(n=n,a=a,b=c,pre_cost=c0,ds=ds)
        if a not in y:return dict(**result,missing='independent_future')
        return dict(**result,Y=y[a],J=(1-c/BUD)*y[a])
    st=(H.w,0,());start=st;states=[start];drows=[];option=[]
    ident=dict(win=win,shard=sh,k=src['k'],root=nroot,b=b,h=src['h'],F=F)
    for dep,row in enumerate(r['choices']):
        _,j,act,ga,sg=row;assert dep==j
        Q=qstate(ctx,st);z=decode(Q,head,late,True)
        z.update(logged_pick=act,logged_best=ga,logged_score=sg,score_error=abs(z['score']-sg))
        if (z['pick'],z['best'])!=(act,ga) or not np.isclose(z['score'],sg,rtol=2.e-5,atol=2.e-9):
            raise ValueError(f'replay mismatch {ident} {dep}: {act,ga,sg} {z}')
        if dep==1:
            q,s0,d0,_,c0=st[2][0]
            unread=(start[0],c0,((q,-1,0,'unread',c0),))
            onlyend=(H.update(start[0],q,s0,'end'),c0,((q,s0%5,d0,'end',c0),))
            z.update(masked=decode(qstate(ctx,unread),head),terminal=decode(qstate(ctx,onlyend),head),
                     first_q=q,first_fee=c0,first_sym=s0,first_d=d0,posterior_tv=float(np.abs(st[0]-start[0]).sum()/2))
        drows.append(z)
        if act<0:break
        _,t,q,d,sym,c,n,nm=r['reads'][dep]
        assert (t,q)==(100+dep,act) and receipt(t,q)==(d,c,sym)
        v,bc,seq=st;nv=H.update(v,q,sym,'full');st=(nv,bc+c,seq+((q,sym,d,'full',c),))
        ac=int(H.utility(nv,bc+c,legal)[1][0]);au=int(H.utility(v,bc+c,legal)[1][0])
        assert (ac,au)==(n,nm)
        z.update(receipt_d=d,receipt_fee=c,receipt_sym=sym,nom_if_seen=ac,nom_if_masked=au)
        states.append(st)
    main=actual_end(st);stop0=actual_end(start)
    for k,v in ((TARGET,main),(OLD,stop0)):
        assert all(v[a]==u for a,u in r['seals'][k].items()) and 'missing' not in v
    stop1=actual_end(states[1]) if len(states)>=2 else None
    if len(states)==2:assert stop1==main
    return dict(**ident,dec=drows,main=main,direct=stop0,stop1=stop1,native_receipts=len(r['receipts']))
def main():
    pars=argparse.ArgumentParser();pars.add_argument('--sample',action='store_true');args=pars.parse_args()
    t=time.monotonic();base,hd,late,inv=read_weights()
    dirs=[RUN/'blind',*[FIELD/f'window_{i:02d}' for i in range(1,6)]]
    rr=[];ncase=0;ncall=0
    if args.sample:
        with gzip.open(dirs[0]/'raw_0_0.jsonl.gz','rb') as f:
            for j,raw in enumerate(stream(f)):
                g=inspect(raw,base,hd,late,0,0);print('sample',j,len(g['dec']),g['main'],g['stop1'])
                if j==2:break
        return
    with gzip.open(O/'blind_decisions.jsonl.gz','xt',encoding='utf8',compresslevel=1) as out:
        for wi,d in enumerate(dirs):
            manifest=rd(d/('window_0.json' if not wi else 'window.json'))
            for a in manifest:
                i=a['i'];p=d/f'raw_{wi}_{i}.jsonl.gz';assert dig(p)==a['raw'];c=0
                with gzip.open(p,'rb') as f:
                    for raw in stream(f):
                        g=inspect(raw,base,hd,late,wi,i);c+=1;ncall+=len(g['dec']);out.write(enc(g)+'\n')
                assert c==a['counts']['cases'];ncase+=c
            print('window',wi,'cumulative cases',ncase,flush=True)
    inv.update(replayed_cases=ncase,replayed_decisions=ncall,readback_seconds=time.monotonic()-t)
    with (O/'inventory.json').open('x',encoding='utf8') as f:json.dump(inv,f,indent=2)
if __name__=='__main__':main()
