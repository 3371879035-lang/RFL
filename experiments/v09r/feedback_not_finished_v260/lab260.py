"""Actual matched continuations. The chooser receives only what has run."""
from pathlib import Path
from copy import copy
import hashlib,json,sys
import numpy as np
from evidence import History,evidence_delta,compile_keys

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/"compose_from_practice_v259"
sys.path.insert(0,str(OLD))
import fieldrun as F

C=json.loads((HERE/"contract.json").read_bytes())
H=C["deadline"]
ARCH=None

def archive():
    global ARCH
    if ARCH is not None:return ARCH
    out=[]
    for p in sorted((OLD/"followup"/"run1"/"data").glob("*.gz")):
        z=F.saved(p)
        for w in z["feedback"]:
            a,b=w["ordinary"],w["first_only"]
            if not b["edits"]:continue
            edit=b["edits"][0];t=edit["t"]
            assert a["trace"][:t]==b["trace"][:t]
            x,y=a["trace"][t:],b["trace"][t:]
            v=dict(id=f'{z["seed"]}/{w["id"]}',age=max(len(x),len(y)),A=x,Q=y,
                    at=t,ctx=edit["ctx"],already=any(q[3] for q in a["trace"][:t]),script=edit["plan"])
            assert all(k is not None for k in evidence_delta(v,v["age"]))
            out.append(v)
    ARCH=tuple(out);return ARCH

class Runner:
    def __init__(self,origin,actor,word=()):
        self.w,self.o,self.recent,self.last=origin
        self.base=actor
        self.step=0;self.trace=[];self.word=tuple(word)
    def fork(self):
        z=copy(self);z.w=F.W.P.fork(self.w);z.recent=list(self.recent);z.trace=list(self.trace);return z
    def active(self):
        return not self.w.done and self.w.t<H
    def frame(self):
        return F.W.public_view(self.o,self.recent,self.last) if self.o.legal[8] else None
    def act(self,frame=None):
        assert self.active()
        q=frame if frame is not None else self.frame()
        if self.step<len(self.word):
            k=self.word[self.step];mode=k//8
            if mode:
                assert q is not None
            page=q["go"][mode] if q is not None else F.W.P.choice(self.o,self.recent,self.last)
            cmd=(page%8+k%8)%8+8*mode
        else:
            cmd=q["go"][F.M.act(self.base.predictor.at(q))] if q is not None else F.W.P.choice(self.o,self.recent,self.last)
        self.o,e=F.W.P.actual_step(self.w,cmd)
        self.trace.append(e);self.recent.append(self.o.hero);self.last=cmd%8;self.step+=1

class Pair:
    def __init__(self,x,actor,i,ctx,word):
        self.a=x.fork();self.q=x.fork()
        for r,w in ((self.a,()),(self.q,word)):
            r.base=actor;r.word=w;r.step=0;r.trace=[]
        self.slot=i;self.ctx=tuple(ctx);self.at=x.w.t;self.script=tuple(word);self.age=0
        self.already=any(v[3] for v in x.trace)
    def fork(self):
        p=copy(self);p.a=self.a.fork();p.q=self.q.fork();return p
    def following(self):
        return sum(r.active() for r in (self.a,self.q))
    def continuation(self,n,money):
        """Single ticks preserve world clocks and charge once per active role."""
        started=self.age;paid=0
        for _ in range(n):
            actors=[r for r in (self.a,self.q) if r.active()]
            if not actors or len(actors)+paid>money:break
            for r in actors:r.act()
            paid+=len(actors);self.age+=1
        return self.age-started,paid
    def view(self,seal=False):
        a,b=(list(r.trace) if seal else r.trace for r in (self.a,self.q))
        return dict(id=self.slot,ctx=self.ctx,at=self.at,already=self.already,script=self.script,age=self.age,A=a,Q=b)

def follow(method,starts,order,seed):
    B=C["budget"]["each_extra_env_steps"]
    left=B;state={i:x.fork() for i,x in starts.items()};turn=[]
    loc={v:i for i,v in enumerate(order)}
    model=History(archive()) if method=="learned" else None
    if model:
        for v in state.values():
            t=v.view(seal=True)
            if not v.following():model.add(dict(t,id=f"current/{seed}/{v.slot}"))
    while left:
        eligible=[p for p in state.values() if 0<p.following()<=left]
        if not eligible:break
        placement=lambda p,q:min(q,H-p.at-p.age,left//p.following())
        if method=="learned":
            opts=[]
            for p in eligible:
                ks={placement(p,h) for h in C["budget"]["learned_requests"]}
                v=p.view()
                for k in sorted(ks):
                    f=model.ask(v,p.age,k,p.following())
                    opts.append((f.order,-loc[p.slot],-k,p,k,f))
            _,_,_,p,d,f=max(opts,key=lambda u:u[:3])
            why=dict(focus=f.focus,p_signed=f.signed,p_certificate=f.exact,expected_cost=f.expected_cost,refs=f.refs)
        else:
            p=min(eligible,key=lambda p:(p.age if method=="spread" else 0,loc[p.slot]))
            d=placement(p,C["budget"]["block_spread_and_deep"]);why=None
        age=p.age;before=evidence_delta(p.view(),age)
        tick,pay=p.continuation(d,left)
        assert tick>0 and 0<pay<=left
        left-=pay
        v=p.view()
        past=evidence_delta(v,p.age)
        turn.append(dict(case=p.slot,age=age,request=d,actual=tick,cost=pay,before=before,after=past,why=why))
        if model and not p.following():
            model.add(dict(p.view(seal=True),id=f"current/{seed}/{p.slot}"))
    return dict(budget=B,spent=B-left,probes=turn,rows={i:p.view() for i,p in state.items()})

def load_parent(i):
    z=F.saved(OLD/"run1"/"data"/f'{F.C["new_seed_start"]+i}.json.gz')
    actor,_=F.restore(i)
    assert actor.identity==z["base"]
    entries=z["policies"]["compose"]
    assert F.make_controller(actor,entries).signature==z["actors"]["compose"]
    return actor,entries

def case(i):
    if F.BANK is None:F.BANK=F.W.P.W.MapBank(F.W.P.MAPS)
    seed=C["seed_start"]+i
    base,entries=load_parent(i)
    A=F.make_controller(base,[])
    ctxmap={tuple(v["ctx"]):v["program"] for v in entries}
    start=C["opportunities"]
    prefix=[];shared={}
    for j in range(start["attempts"]):
        ticket=start["start"]+j
        r=Runner(F.fresh(seed,"train",ticket),base)
        point=None
        while r.active():
            f=r.frame()
            k=F.M.key(base.rep,f) if f is not None else None
            if k in ctxmap:
                point=Pair(r,base,ticket,k,ctxmap[k]);break
            r.act(f)
        prefix.append(dict(id=ticket,map=int(r.w.map_id),execution=r.trace,observed=f if point is not None else None,
                           step_count=len(r.trace),matched=point is not None))
        if point is not None:
            _,charge=point.continuation(start["shared_age"],2*start["shared_age"])
            assert charge==len(point.a.trace)+len(point.q.trace)
            shared[ticket]=point
    sched=np.random.default_rng(np.random.SeedSequence([260193,seed])).permutation(list(shared)).tolist()
    report={m:follow(m,shared,sched,seed) for m in C["methods"]}
    data={k:v.view() for k,v in shared.items()}
    keys={m:compile_keys(z["rows"],{i:v["age"] for i,v in z["rows"].items()},m) for m,z in report.items()}
    keys["short"]=compile_keys(data,{},"short")
    actors={m:F.make_controller(base,[e for e in entries if tuple(e["ctx"]) in keep]) for m,keep in keys.items()}
    actors["baseline"]=A
    r=C["retention"]
    def panel(n,start,roles,fresh):
        out=[]
        for j in range(n):
            k=start+(2*j if fresh else j)
            f=F.fresh(seed,"v260-locked-held" if fresh else "train",k)
            out.append(dict(id=k,map=int(f[0].map_id),out={a:F.run(f,actors[a],H)[0] for a in roles}))
        return out
    validation=panel(r["training_episodes"],r["train_start"],r["roles"],False)
    governance={}
    for m in (*C["methods"],"short"):
        f=[t for e in validation for t in F.task_delta(e["out"]["baseline"],e["out"][m])]
        keep=1 in f and -1 not in f
        governance[m]=keep
        actors[m+"_retained"]=actors[m] if keep else A
    held=panel(r["held_episodes"],r["held_start"],r["held_roles"],True)
    # Independent environment execution, unavailable to every learning or selection function above.
    oracle={}
    for k,p0 in shared.items():
        p=p0.fork()
        ticks,paid=p.continuation(H,2*H)
        assert not p.following()
        oracle[k]=dict(p.view(),additional_steps=paid)
    packed=dict(seed=seed,baseline=A.signature,rep=base.rep,entries=entries,prefix=prefix,
        archive_cases=len(archive()),shared=data,order=sched,methods=report,compiled={m:sorted(k) for m,k in keys.items()},
        actors={k:v.signature for k,v in actors.items()},retained=governance,validation=validation,held=held,oracle=oracle)
    return packed
