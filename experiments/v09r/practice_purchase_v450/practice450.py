"""Physical forks: the only way to get a receipt is to run an ordinary complete comparison."""
from pathlib import Path
import sys, os
for _var in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_var]='1'
HERE=Path(__file__).resolve().parent
BASE=HERE.parent/'action_practice_v449'
sys.path.insert(0,str(BASE))
from arena449 import E, old, w, Plant, feat, compact_receipt, dy, process, price, Counter, np, rd, wr, enc, dig, time, gzip, ProcessPoolExecutor
from net449 import Agent, torch, nn, fn, tf, M, N, S, BUD, sgn

SEED=4501210
ROOTS={'train':7100450000000,'blind':7500450000000,'smoke_train':7900450000000,'smoke_blind':8100450000000}
TESTS=2; CHECKS=4
SAMPLES=(6,5)

class Source:
    def __init__(self,i,part,out):
        self.i=i;self.seed=SEED;self.tag='blind' if 'blind' in part else 'trial'
        cfg=rd(E.old.ev.S4/'run1'/'start.json')['cfg']
        cfg['seed']=self.seed;cfg['starts'][self.tag]=ROOTS[part]
        self.cfg=cfg
        self.S,self.lib,self.ip,self.early,self.late=E.old.ev.sameC((cfg,out/'world'),i,None)
        self.ag={k:E.old.ev.Learner(E.old.ev.V5/'feedback_v405',i,k) for k in 'UT'}
        self.pr={k:E.old.ev.oldmodel(i,k) for k in 'UT'}
        self.stuff=old.tools447()
    def cases(self,win,n,ct,until):
        specs=self.S.panel(self.tag,win,84)[0]
        for k in 'UT':
            z=specs[k]
            b=E.old.ev.V.public_rule(z,self.lib[k],self.ip[k])[0]
            args=(self.S,self.cfg,k,z,b,self.tag,win,self.early[k],self.late[k],E.Null())
            orig=E.Quiet(*args);boards=[old.Lab447(p,*args) for p in old.P0]
            rnd=np.random.default_rng(self.seed+self.i*96293+win*491+int(k=='T')*1223+int(self.tag=='blind')*2473)
            for h0 in rnd.permutation(np.flatnonzero(z['reach']))[:n]:
                if time.monotonic()>=until:return
                h=int(h0);r,pack=E.old.ordinary(orig,self.ag[k],z,h,self.pr[k],rnd)
                ct['arrivals']+=1;ct['failed']+=int(r['failed'])
                if pack is not None:
                    public,ep=pack
                    a,*others=[tuple(map(int,x)) for x in r['opts']]
                    b=next((x for x in others if x[0]!=a[0]),None)
                    if b is not None:
                        rules=sorted((a,b));j=E.Case(orig,r,ep,rules);ties=[];tv=[]
                        for t in (0,1):
                            f,rr=j.obs(t,(0,3));ties.append([rr[0]['bit'],rr[3]['bit'],f['bit']]);tv.append(j.confirm(t,3))
                        if np.all(E.nn(np.asarray(tv))==0):
                            ct['enrolled']+=1
                            src=dict(i=self.i,k=k,w=win,h=h,root=int(r['rt']),g=r['g'],r=rules,ties=ties,original=E.reduced(public),x=E.packx(public,rules,r['g'],ties).tolist(),early_legal=np.asarray(orig.start(h)['legal'],bool).tolist())
                            yield src,[E.Case(t0,r,ep,rules) for t0 in boards]
                for t0 in (orig,*boards):old.clear(t0)
                for t0 in boards:t0.ctrl447.clear()

class ValueNet(nn.Module):
    def __init__(self,width):
        super().__init__();self.width=width
        self.layers=nn.Sequential(nn.Linear(width,96),nn.LayerNorm(96),nn.SiLU(),nn.Linear(96,56),nn.SiLU(),nn.Linear(56,5))
        with torch.no_grad():
            self.layers[-1].weight.mul_(.15)
            self.layers[-1].bias.copy_(tf([-5.,0.,-5.,-2.,-2.]))
    def forward(self,x):
        return self.layers(x)
    @torch.inference_mode()
    def gain(self,x):
        t=self(tf(x));p=t[:,:3].softmax(-1);u=2*t[:,3:].sigmoid()
        return (p[:,2]*u[:,1]-p[:,0]*u[:,0]).numpy()

def feature_width(agent):
    # X, A, mode weights, 5 prospective terminal bins, 5 future bins, plus 13 practice features.
    return len(agent.bank['mx'])+int(agent.net.f[0].in_features-56)+M+10+13

def load_value(p,width):
    if p is None:return None
    m=ValueNet(width);m.load_state_dict(torch.load(p,map_location='cpu',weights_only=True)['model']);m.eval();return m

class Quote:
    def __init__(self,H,xn,A,state,lim):
        v,b,seq=state
        W=H.L.transpose(1,2,0)*v
        prob=W.sum(-1);W=W/prob[:,:,None]
        u0,nom,_=H.utility(v,b,H.valid)
        self.nom=int(nom[0]);self.base=float(u0[0])
        self.legal=H.valid.copy();self.legal[H.F]=False
        order=(v@H.mu).copy();order[~self.legal]=-np.inf
        self.lead=self.nom if self.nom!=H.F else int(order.argmax())
        U=(W@H.base).reshape(N,S,4,N)
        off=np.maximum(0,1-(b+H.c[:,None,None]+np.arange(1,5)[None,:,None]*H.c[None,None,:])/BUD)
        U*=off[:,None,:,:];U[:,:,:,~self.legal]=-1e6
        best=U.reshape(N,S,-1).argmax(-1)
        vals=np.maximum(0,U.reshape(N,S,-1).max(-1));actions=np.where(vals>0,best%N,H.F)
        ev=(prob*vals).sum(-1);self.analytic=ev-self.base
        disp=np.sqrt((prob*(vals-ev[:,None])**2).sum(-1))
        pm=(prob*(actions!=self.nom)).sum(-1);pl=(prob*(actions==self.lead)).sum(-1);pf=(prob*(actions==H.F)).sum(-1)
        d=(v@H.dv.reshape(M,-1)).reshape(N,5)
        y=(v@H.yv.reshape(M,-1)).reshape(N,5)
        self.ft=np.column_stack((np.tile(xn,(N,1)),A,np.tile(v,(N,1)),d,y,H.c/42,
            np.full(N,b/BUD),np.full(N,(lim-len(seq))/TESTS),np.full(N,self.base),
            ev,disp,pm,pl,pf,((actions==np.arange(N)[:,None])*prob).sum(-1),
            np.arange(N)==self.lead,np.arange(N)==(seq[-1][0] if seq else -1),
            np.full(N,seq[-1][2]/2 if seq and seq[-1][3]!='unread' else 0))).astype('f4')

class Desk:
    def __init__(self,g,H,xn,A,note,ct):
        self.g=g;self.H=H;self.xn=xn;self.A=A;self.note=note;self.ct=ct;self.memo={};self.quotes={}
    def buy(self,t,a):
        k=(int(t),int(a))
        if k not in self.memo:
            g=self.g;ref,rr=g.trial(t,[a]);F=g.F
            self.memo[k]=(int(dy(ref,rr,g.g,F,a)),process(rr[F],rr[a],g.rules),price(ref,rr,F,a))
            self.note('receipt',[t,a,compact_receipt(ref,rr)])
            self.ct['unique_paid_pairs']+=1;self.ct['unique_paired_steps']+=self.memo[k][2]
        return self.memo[k]
    def public_quote(self,state):
        _,cost,seq=state;key=(cost,seq)
        if key not in self.quotes:self.quotes[key]=Quote(self.H,self.xn,self.A,state,TESTS)
        return self.quotes[key]
    def ask(self,state,q,label,route):
        v,b,seq=state;t=100+len(seq);before=self.public_quote(state).nom
        assert len(seq)<TESTS and self.H.valid[q] and q!=self.g.F
        self.note('ask',[label,t,q,route,b,before])
        d,z,c=self.buy(t,q);sym=self.H.symbol(z,d)
        nxt=self.H.update(v,q,sym,route)
        after=int(self.H.utility(nxt,b+c,self.H.valid)[1][0])
        unread=int(self.H.utility(v,b+c,self.H.valid)[1][0])
        self.note('read',[label,t,q,None if route=='unread' else d,
                         sym if route=='full' else sym%5 if route=='end' else None,c,after,unread])
        chosen=(q,sym if route=='full' else sym%5 if route=='end' else -1,d if route!='unread' else 0,route,c)
        return (nxt,b+c,seq+(chosen,)),(q,d,c,after!=unread)
    def finish(self,state,name,asked):
        H=self.H;v,b,seq=state;F=self.g.F
        n=int(H.utility(v,b,H.valid)[1][0]);c0=b;ds=[]
        self.note('nominate',[name,n,b,seq])
        if n!=F:
            for i in range(CHECKS):
                more=H.gate(v,n,b,sum(ds),CHECKS-i)
                if i and not more:break
                d,z,c=self.buy(130+i,n)
                b+=c;ds.append(d);v=H.update(v,n,H.symbol(z,d),'full')
        a=n if sum(ds)>0 else F
        self.note('seal',[name,n,a,c0,b,ds])
        assert b<=BUD
        return (n,a,b,len(seq),len(ds),sum(1 for p in asked if p[3]),sum(int(p[1]!=0) for p in asked),c0)
    def future(self,all_final,count):
        y=np.zeros((count,N),'i1');g=self.g;acts=sorted(set(all_final)|{g.F})
        for i,t in enumerate(range(270,270+count)):
            ref,rr=g.trial(t,acts)
            for a in acts:y[i,a]=dy(ref,rr,g.g,g.F,a)
            self.note('apply',[t,compact_receipt(ref,rr)])
            self.ct['future_program_runs']+=len(rr)
            self.ct['future_steps']+=ref['steps']+sum(len(rr[a]['sub']) for a in acts)
        return y

def vote(Q,head,mode='full',force=False):
    val=Q.analytic if head is None else head.gain(Q.ft)
    legal=np.flatnonzero(Q.legal)
    cand=np.array([Q.lead]) if mode=='ordinary' else legal
    a=int(cand[np.argmax(val[cand])]);g=float(val[a])
    return (a if g>0 or force else -1),a,g,val

def study_path(d,start,head,name,mode='full',route='full',maxq=TESTS,force=False):
    st=start;reads=[]
    while len(st[2])<maxq:
        Q=d.public_quote(st);q,a,b,_=vote(Q,head,mode,force)
        d.note('choose',[name,len(st[2]),q,a,b])
        if q<0:break
        st,r=d.ask(st,q,name,route);reads.append(r)
    return d.finish(st,name,reads),reads

def probes(d,st,hd,n,rng,name):
    Q=d.public_quote(st);live,a,g,_=vote(Q,hd)
    q0=vote(Q,None)[1];options=list(dict.fromkeys([Q.lead,a,q0]))
    opts=np.flatnonzero(Q.legal)
    for s0 in rng.permutation(opts):
        p=int(s0)
        if p not in options and len(options)<n:options.append(p)
    d.note('menu',[name,options,live,a,g,Q.nom,Q.lead])
    return Q,live,options

def collect_case(d,head,rng,rt,b,count):
    st=(d.H.w,0,());Q,act,qs=probes(d,st,head,SAMPLES[0],rng,'first')
    # The pre-update policy's real first question, or explicit exploration if it would skip.
    active=(act>=0 and rng.random()>=.23)
    entry=act if active else int(rng.choice(qs))
    d.ct['active_first']+=int(active);d.ct['exploratory_first']+=int(not active)
    d.note('entry',[entry,active])
    blank=d.finish(st,'first.direct',[]);first=[];extra=None
    for q in qs:
        name=f'first.{q}';st1,r=d.ask(st,q,name,'full')
        if q!=entry:
            fin,_=study_path(d,st1,head,name+'.downstream');first.append(fin);continue
        Q1,a1,qs1=probes(d,st1,head,SAMPLES[1],rng,name+'.second')
        b1=d.finish(st1,name+'.stop',[]);pp=[]
        for q1 in qs1:
            name1=f'{name}.second.{q1}';st2,s=d.ask(st1,q1,name1,'full')
            pp.append(d.finish(st2,name1,[s]))
        extra=(Q1,qs1,b1,pp)
        first.append(b1 if a1<0 else pp[qs1.index(a1)])
    Q1,qs1,b1,pp=extra
    y=d.future([o[1] for o in [blank,b1,*first,*pp]],count).mean(0)
    def utility(o):return (1-o[2]/BUD)*float(y[o[1]])
    for depth,ctx,aa,ref,forks in ((0,Q,qs,blank,first),(1,Q1,qs1,b1,pp)):
        base=utility(ref);u=np.array([utility(o) for o in forks],'f4');v=u-np.float32(base)
        d.ct['label_pairs']+=len(aa);d.ct['target_pos']+=int(sum(v>0));d.ct['target_neg']+=int(sum(v<0));d.ct['target_zero']+=int(sum(v==0))
        d.note('teach',[depth,aa,ref,forks,base,u])
        yield dict(x=ctx.ft[aa].astype('f2'),y=v,rt=np.repeat(rt,len(aa)),b=np.repeat(b,len(aa)),dep=np.repeat(depth,len(aa)),q=aa)

def judge_case(d,models,last):
    st=(d.H.w,0,());answer={};do={}
    def go(name,h,mode='full',route='full',n=TESTS,force=False):
        answer[name],do[name]=study_path(d,st,h,name,mode,route,n,force)
    go('v449',None);go('initial_ordinary',None,'ordinary');go('no_extra',None,n=0)
    for tag,head in models:
        go('self_'+tag,head);go('ordinary_'+tag,head,'ordinary')
    final=dict(models)[last]
    go('same_count',final,'ordinary',n=answer['self_'+last][3],force=True)
    go('terminal_only',final,route='end');go('unread',final,route='unread')
    y=d.future([o[1] for o in answer.values()],32)
    return list(answer),np.asarray(list(answer.values()),'i2'),y[:,[o[1] for o in answer.values()]].T

PLAYER=None
def worker(args):
    global PLAYER
    if PLAYER is None:PLAYER=Agent('learned')
    part,run,i,win,n,paths,until=args;out=Path(run)
    cnt=Counter();src=Source(i,part,out);width=feature_width(PLAYER)
    teaching='train' in part
    models=[(k,load_value(p,width)) for k,p in paths];head=models[-1][1];last=models[-1][0]
    rng=np.random.default_rng(SEED+win*17011+i*13981+int(part.startswith('smoke'))*983)
    p=out/f'raw_{win}_{i}.jsonl.gz';rows=[];arms=[]
    with gzip.open(p,'xt',encoding='utf8',compresslevel=1) as f:
        def note(k,v):f.write(enc([k,v])+'\n')
        for s,boards in src.cases(win,n,cnt,until):
            note('source',s)
            pairs,_=old.inherited(s,boards,src.stuff,note,cnt)
            for b,(j,lan) in enumerate(pairs):
                v=lan[1]
                if not v['g']:continue
                cnt['cases']+=1
                g=Plant(j,s,v['F']);F=g.F;X=np.asarray(v['X'],'f4');A=feat(g.rules,F,g.old,g.legal,g.g)
                H=PLAYER.begin(X,A,F,g.legal);D=Desk(g,H,(X-PLAYER.bank['mx'])/PLAYER.bank['sx'],A,note,cnt)
                note('public',[b,F,v['X'],A,g.legal])
                if teaching:rows.extend(collect_case(D,head,rng,s['root'],b,8 if part.startswith('smoke') else 16))
                else:
                    arms,policy,y=judge_case(D,models,last)
                    rows.append(dict(rt=s['root'],b=b,group=8*win+i,k=s['k'],result=policy,Y=y,F=F))
                note('end_case',[s['root'],b])
    path=out/f'data_{win}_{i}.npz'
    pack={}
    if rows:pack={k:(np.concatenate if teaching else np.stack)([r[k] for r in rows]) for k in rows[0]}
    else:cnt['empty_shards']+=1
    np.savez_compressed(path,**pack)
    meta=dict(i=i,win=win,counts=dict(cnt),raw=dig(p),data=dig(path),name=path.name,arms=arms)
    wr(out/f'exit_{win}_{i}.json',meta)
    return meta
