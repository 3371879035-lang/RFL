from model452 import *
from arena449 import compact_receipt
from collections import Counter
import gzip,time
GLOB=None
def every_seal(H,weights,spent,legal,ds,ss,cs):
    """Original adaptive verification, batched across states and nominees. Time-i only uses preceding real signs."""
    n=len(spent);F=H.F;ii=np.arange(N);wn=np.broadcast_to(weights[:,None,:],(n,N,len(H.w))).copy()
    c=np.broadcast_to(np.asarray(spent)[:,None],(n,N)).copy().astype('i2');tot=np.zeros_like(c);nc=np.zeros_like(c)
    active=np.broadcast_to(legal&(ii!=F),(n,N)).copy();mu=H.mu.T
    for j in range(4):
        if j:
            vals=[np.where(tot>0,(1-c/BUD)*np.sum(wn*mu,axis=-1),0.)]
            s0=ds[:j].sum(0)
            for k in range(1,4-j+1):
                gt=(np.arange(4*k+1)[None,:]-2*k+s0[:,None])>0
                law=np.sum(H.powers[k]*gt[None,:,:],axis=-1).T
                vals.append(np.maximum(0,1-(c+k*H.c)/BUD)*np.sum(wn*mu*law,axis=-1))
            active&=np.argmax(np.stack(vals,-1),axis=-1)!=0
        nc+=active;tot+=ds[j]*active;c+=cs[j]*active
        l=H.L[:,ii,ss[j]].T;wn=wn*l[None];wn/=wn.sum(-1,keepdims=True)
    a=np.where(tot>0,ii,F).astype('i2')
    return a,c,nc,tot
def scalar_check(H,ws,bs,legal,ds,ss,cs,out):
    for idx,(v0,b0) in enumerate(zip(ws,bs)):
        for j in np.flatnonzero(legal):
            n=int(j);w=v0.copy();b=int(b0);valid=[]
            if n!=H.F:
                for i in range(4):
                    if i and not H.gate(w,n,b,sum(valid),4-i):break
                    b+=int(cs[i,n]);valid.append(int(ds[i,n]));w=H.update(w,n,int(ss[i,n]),'full')
            assert (n if sum(valid)>0 else H.F,b,len(valid),sum(valid))==tuple(int(t[idx,n]) for t in out)
def pairs_and_models():
    global GLOB
    if GLOB is None:
        a=p.Agent('learned');b=p.load_value(K.OLD,279);net=K.Net()
        ck=torch.load(V451,map_location='cpu',weights_only=True);net.load_state_dict(ck['model'])
        GLOB=(a,b,net.eval(),ck['price'])
    return GLOB
def attend(s,j,v,pl,cal,kind,note,ct,compare):
    ag,base,oldnet,px=pairs_and_models()
    g=p.Plant(j,s,v['F']);F=g.F;X=np.asarray(v['X'],'f4');A=p.feat(g.rules,F,g.old,g.legal,g.g)
    H=ag.begin(X,A,F,g.legal);D=p.Desk(g,H,(X-ag.bank['mx'])/ag.bank['sx'],A,note,ct);P=K.Policy(D,base,oldnet,px,note)
    st0=P.init;first=P.question(st0,'old_self')[0]
    if first<0:
        ct['prefix_skipped']+=1;note('skip452',[]);return None
    st=P.ask(st0,first);x,a0,F,pr,legal=context(P,st);oldlead=P.view(st)['Q'].lead
    Aplan=plan(pl,(x,a0,F,pr,legal),oldlead);top=Aplan['top'];lead=Aplan['ord'];direct=Aplan['direct']
    ost=P.question(st,'full')[0];oor=P.question(st,'ordinary')[0]
    qs=list(map(int,np.flatnonzero(legal&(np.arange(N)!=F)))) if kind=='actor' else list(dict.fromkeys([top,lead]+([a for a in (ost,oor) if a>=0] if kind=='field' else [])))
    qb={q:cal.pred(Aplan,q) for q in set([top,lead])};active=qb[top][0]>0;ord_on=qb[lead][0]>0
    public=dict(X=X,A=A,F=F,valid=legal,first=first,first_fee=st[1],a0=a0)
    note('public452',public)
    note('pre452',dict(top=top,lead=lead,direct=direct,a0=a0,old_q=[ost,oor],test=qs,policy_buys=[bool(active),bool(ord_on)],
          programs=Aplan['table'],p=Aplan['pi'],prior=Aplan['prior'],fixed=Aplan['fixed'],rival=Aplan['rival'],rival_delta=Aplan['cond'],
          marginal_rival=Aplan['rivalavg'],forecast=Aplan['raw'],predicted_switch=Aplan['switch'],calibrated={q:y for q,y in qb.items()}))
    states=[st];sym=np.full(N,-1,'i2')
    for q in qs:
        tq=P.ask(st,q);states.append(tq);sym[q]=tq[2][-1][1]
    ix={q:i+1 for i,q in enumerate(qs)};ws=np.stack([t[0] for t in states]);bs=np.array([t[1] for t in states],'i2')
    def route(q):return int(Aplan['table'][q,sym[q]])
    if kind=='field':
        chosen={}
        def put(name,q,a):chosen[name]=(q,int(a))
        def auto(name,q,on):put(name,q,route(q)) if on else put(name,-1,direct)
        auto('self',top,active);auto('ordinary',lead,ord_on);auto('forced_plan',top,True);put('paid_fixed',top,Aplan['fixed'][top])
        auto('forced_ordinary',lead,True);put('direct',-1,direct);auto('no_calibration',top,Aplan['raw'][top]>0)
        auto('yoked_ordinary',lead,active);put('direct_fixed',-1,Aplan['fixed'][top]);put('rival_paid',top,Aplan['rival'][top]);put('paid_direct',top,direct)
        for name,q in [('v451_self',ost),('v451_ordinary',oor)]:put(name,q,P.view(states[ix[q]])['nom'] if q>=0 else a0)
        assert set(chosen)==set(ARMS);note('nominations452',chosen)
    # Compare all nominee-verification paths with common physical randomness, original gate and actual per-path price.
    ds=np.zeros((4,N),'i2');ss=ds.copy();cs=ds.copy();acts=list(map(int,np.flatnonzero(legal)))
    for j0 in range(4):
        t=130+j0;ref,rr=g.trial(t,acts);note('confirm452',[t,compact_receipt(ref,rr)])
        ct['confirm_real_programs']+=len(rr);ct['confirm_real_steps']+=ref['steps']+sum(len(o['sub']) for o in rr.values())
        z=np.stack([p.process(rr[F],rr[a],g.rules) for a in acts])
        from net449 import zcode
        d=np.array([p.dy(ref,rr,g.g,F,a) for a in acts],'i2')
        ds[j0,acts]=d;cs[j0,acts]=[p.price(ref,rr,F,a) for a in acts];ss[j0,acts]=5*zcode(z,ag.bank)+d+2
    af,co,nc,tt=every_seal(H,ws,bs,legal,ds,ss,cs)
    if compare:
        scalar_check(H,ws,bs,legal,ds,ss,cs,(af,co,nc,tt));ct['scalar_gate_paths']+=int(len(ws)*sum(legal))
    assert np.max(co[:,legal])<=BUD
    note('sealed452',[qs,bs,af,co,nc,tt])
    def seal(q,n):
        i=0 if q<0 else ix[q]
        return [int(n),int(af[i,n]),int(co[i,n]),int(bs[i]),int(nc[i,n]),int(tt[i,n]),int(q)]
    if kind=='field':wpol=np.array([seal(*chosen[n]) for n in ARMS],'i2');term=list(map(int,np.unique(wpol[:,1])))
    else:term=list(map(int,np.unique(af[:,legal])))
    term=sorted(set(term)|{F});reps=32 if kind=='field' else 16;ys=np.zeros((reps,N),'i1')
    for i in range(reps):
        ref,rr=g.trial(270+i,term);note('future452',[270+i,compact_receipt(ref,rr)])
        ct['future_real_programs']+=len(rr);ct['future_real_steps']+=ref['steps']+sum(len(o['sub']) for o in rr.values())
        for n in term:ys[i,n]=p.dy(ref,rr,g.g,F,n)
    Y=ys.mean(0);J=(1-co/BUD)*Y[af];ct['post_first_cases']+=1;ct['actual_second_test_pairs']+=len(qs)
    if kind=='actor':
        post=np.zeros((N+1,N),'i2');cost=post.copy();post[0]=af[0];cost[0]=co[0]
        for q in qs:post[1+q]=af[ix[q]];cost[1+q]=co[ix[q]]
        ncand=int(sum(legal)-1);ct['paired_nominee_routes']+=len(qs)*ncand
        ct['distinct_deployments_in_pairs']+=int((af[1:,legal]!=af[1:,a0,None]).sum())
        return dict(x=x.astype('f2'),lp=np.log(pr.clip(1e-30)).astype('f2'),mask=legal,F=F,a0=a0,obs=sym,
                    af=post.astype('i1'),cost=cost,Y=Y.astype('f4'))
    if kind=='critic':
        rows=[]
        for q in qs:
            i=ix[q];n=route(q);fx=Aplan['fixed'][q];z=np.array([J[i,n]-J[0,direct],(co[i,n]-co[0,direct])/BUD,J[i,n]-J[i,fx]],'f8')
            rows.append([predictors(Aplan,q),z,q,int(q==top),cal.pred(Aplan,q)])
        ct['selected_plan_pairs']+=len(rows);ct['positive_selected_top']+=int(rows[0][1][0]>0);ct['negative_selected_top']+=int(rows[0][1][0]<0)
        return rows
    q=top;obs=int(sym[q]);i=ix[q];a=Aplan['rival'][q];fx=Aplan['fixed'][q];rv=J[i,a]-J[i,fx]
    forecast=np.r_[Aplan['raw'][q],qb[q],Aplan['pi'][q,obs],pr[q,obs],Aplan['cond'][q,obs],Aplan['rivalavg'][q],rv,
             1-Aplan['mass'][q].max(),1-Aplan['mass'][q,fx],Aplan['switch'][q],Aplan['pi'][q].max()]
    return dict(policy=wpol,Y=ys[:,wpol[:,1]].T,fore=forecast,meta=np.array([first,top,lead,direct,a0,fx,a,obs,route(q),F],'i2'))
def worker(args):
    part,i,win,dpath,cp,caldata,n,until=args;kind=part.split('_')[-1];out=Path(dpath);src=Source(i,part,out)
    ct=Counter();pl=actor_load(cp);cal=Calibration(caldata);rows=[];raw=out/f'raw_{i}.jsonl.gz'
    with gzip.open(raw,'xt',encoding='utf8',compresslevel=1) as f:
        def note(k,v):f.write(p.enc([k,v])+'\n')
        for s,boards in src.cases(win,n,ct,until):
            note('source452',s);pairs,_=p.old.inherited(s,boards,src.stuff,note,ct)
            for b,(j,line) in enumerate(pairs):
                v=line[1]
                if not v['g']:continue
                key=[int(s['root']),s['k'],int(win),int(i),int(s['h']),int(b)]
                note('case452',key);ct['arrived_branches']+=1
                a=attend(s,j,v,pl,cal,kind,note,ct,part.startswith('smoke') or ct['post_first_cases']==0)
                if a is not None:
                    ident=dict(root=key[0],kind=s['k'],loc=np.array(key[2:],'i8'))
                    if kind=='critic':
                        rows.extend(dict(**ident,features=x,targets=y,q=q,top=t,pre=z) for x,y,q,t,z in a)
                    else:rows.append(dict(**ident,**a))
                note('end452',key)
    file=out/f'data_{i}.npz';np.savez_compressed(file,**({k:np.stack([a[k] for a in rows]) for k in rows[0]} if rows else {}))
    return dict(i=i,win=win,counts=dict(ct),data=p.dig(file),raw=p.dig(raw),file=file.name)
