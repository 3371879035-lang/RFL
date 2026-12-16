"""Run an adopted strategy and actual controlled alternatives on the native pursuit world."""
from importlib.util import spec_from_file_location,module_from_spec
from revision import C,V264,strategy
S=spec_from_file_location("v264_pursuit_for_recurrent",V264/"chase.py")
E=module_from_spec(S);S.loader.exec_module(E)
P=E.P;L=E.L;F=E.F;W=E.W
H=C["horizon"]

def activate(r,initial,frame):
    if frame is None or F.M.key(initial.base.rep,frame)!=initial.scope:return None
    a,o=E.public_values(r.o,frame,r.recent,r.last,True)
    if initial.net.at(a):return dict(atoms=a,public=o)
    return None

def prepare(seed,phase,k,initial,search):
    r=L.Runner(F.fresh(seed,phase,k),initial.base)
    map_=int(r.w.map_id);record=dict(id=str(k),phase=phase,map=map_,prefix=None,alternatives=[],point=None,
                                    complete=False,steps=None)
    def sell(v,o,source,paid):
        record.update(prefix=v.trace,point=o,complete=not v.active(),steps=paid,source=source,at=v.w.t)
        return record,v if o is not None else None
    while r.active():
        f=r.frame()
        if f is not None and F.M.key(initial.base.rep,f)==initial.scope:
            p=activate(r,initial,f)
            if p is not None:return sell(r,p,"natural",len(r.trace))
            if search:
                n=len(r.trace)
                for a in range(8):
                    if not r.o.legal[a]:continue
                    q=r.fork()
                    q.o,ev=W.P.actual_step(q.w,a);q.trace.append(ev);q.recent.append(q.o.hero);q.last=a
                    n+=1;record["alternatives"].append(ev)
                    p=activate(q,initial,q.frame()) if q.active() else None
                    if p is not None:return sell(q,p,"real alernative prefix",n)
                return sell(r,None,"no activation",n)
        r.act(f)
    return sell(r,None,"terminal",len(r.trace))

def finish(raw,r,initial,chosen,actor):
    w=W.P.fork(r.w);o=r.o;recent=list(r.recent);last=r.last
    word,again=chosen;remaining=H-raw["at"];space=[]
    current=word;triggers=[dict(t=0,word=word,explicit=True)] if word else []
    redo=F.C["common"]["step_budget"];next_=redo
    slots=[]
    for i in range(remaining):
        f=W.public_view(o,recent,last) if o.legal[8] else None
        if not current and again and i>=next_ and f is not None and F.M.key(initial.base.rep,f)==initial.scope:
            v,_=E.public_values(o,f,recent,last)
            if initial.net.at(v):
                current=initial.word;next_=i+redo
                triggers.append(dict(t=i,word=current,explicit=False))
        if current:
            k=current[0];current=current[1:];mode=k//8
            if mode:
                assert f is not None
                page=f["go"][1]%8+8
            else:page=f["go"][0]%8 if f is not None else W.P.choice(o,recent,last)%8
            a=(page%8+k%8)%8+8*mode
            slots.append([i,k,page])
        else:a=f["go"][F.M.act(initial.base.predictor.at(f))] if f is not None else W.P.choice(o,recent,last)
        o,ev=W.P.actual_step(w,a);space.append(ev);recent.append(o.hero);last=a%8
        if w.done:break
    result=W.result(raw["prefix"]+space,H)
    return dict(actor=actor,chosen=chosen,req=result["req"],suffix=space,steps=len(space),
                triggers=triggers,slots=slots)

def play(pair,initial,policy):
    raw,r=pair
    if r is not None:
        return finish(raw,r,initial,policy.at(raw["point"]["atoms"]),policy.id)
    assert raw["complete"]
    outcome=W.result(raw["prefix"],H)
    return dict(actor=policy.id,chosen=None,req=outcome["req"],suffix=[],steps=0,triggers=[],slots=[])

def batch(seed,phase,base,ordinary,seek,focal,attempts,initial,odd=False):
    stride=2 if odd else 1
    normal=[prepare(seed,phase,base+k*stride,initial,False) for k in range(ordinary)]
    searches=[];targets=[]
    for q in range(attempts):
        x=prepare(seed,phase,seek+q*stride,initial,True);searches.append(x[0])
        if x[1] is not None:targets.append(x)
        if len(targets)>=focal:break
    return dict(ordinary=[r for r,_ in normal],searches=searches),normal,targets

def original_check(pair,initial,policy,done):
    raw,r=pair
    source=(r.w,r.o,r.recent,r.last)
    result=E.whole(source,initial,H-raw["at"],any(e[3] for e in raw["prefix"]))
    assert result["trace"]==done["suffix"] and result["req"]==done["req"] and done["actor"]==result["actor"]==initial.identity
    return dict(task=raw["id"],actual=result)
