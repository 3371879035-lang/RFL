"""Privilege-free scopes from public observations; all selected plans physically executed."""
from pathlib import Path
from types import SimpleNamespace
import hashlib,json,sys
HERE=Path(__file__).resolve().parent
PREV=HERE.parent/"feedback_not_finished_v260"
sys.path.insert(0,str(PREV))
import lab260 as L
from evidence import evidence_delta
from design import inquiry,label,evaluate,METHODS

C=json.loads((HERE/"contract.json").read_bytes())

def previous(i):
    return (PREV/"run1"/"data"/f"{26029100+i}.json.gz",
            PREV/"challenge"/"run1"/"data"/f"{26073100+i}.json.gz")

def old_facts(i,base,entries):
    book={}
    for k,path in enumerate(previous(i)):
        v=L.F.saved(path)
        assert v.get("baseline",v.get("base"))==base and v["entries"]==entries
        obs={str(p["id"]):(p["observed"] if k==0 else p["obs"]) for p in v["prefix"]}
        for j,s in v["shared"].items():
            # Prefer actually shared complete data: otherwise the first method that really saw it.
            raw=None;branch=None
            for m,t in [("shared",s),*((n,r["rows"][j]) for n,r in v["methods"].items())]:
                d=evidence_delta(t,t["age"])
                if None not in d:
                    raw=d;branch=m;break
            if raw is None:continue
            x=tuple(s["ctx"]);r=[int(q) for q in obs[j]["atoms"]]
            info=dict(id=f"old/{k}/{j}",source=branch,atoms=r,delta=raw,y=label(raw))
            book.setdefault(x,[]).append(info)
    both=[(k,v) for k,v in book.items() if {0,2}<={x["y"] for x in v}]
    if not both:return (),[],0
    def pref(e):
        k,v=e;return (-min(sum(q["y"]==i for q in v) for i in (0,2)),-len(v),k)
    k,data=min(both,key=pref)
    return k,data,len(both)

def collect(seed,actor,scope,word,phase,start,n,max_matches,hold=False):
    pool={};visits=[]
    for k in range(n):
        i=start+2*k if hold else start+k
        a=L.Runner(L.F.fresh(seed,phase,i),actor)
        p=None;probe=None
        while a.active():
            o=a.frame()
            if o is not None and L.F.M.key(actor.rep,o)==scope:
                p=L.Pair(a,actor,i,scope,word);probe=o;break
            a.act(o)
        visits.append(dict(id=i,map=int(a.w.map_id),trace=a.trace,obs=probe))
        if p is not None:pool[str(i)]=p,dict(id=str(i),atoms=[int(v) for v in probe["atoms"]])
        if len(pool)==max_matches:break
    return visits,pool

def probed(i,pool):
    v,e=pool[i];p=v.fork()
    _,spent=p.continuation(128,256)
    trace=p.view()
    assert not p.following()
    diff=evidence_delta(trace,p.age);assert None not in diff
    return dict(**e,y=label(diff),delta=diff,physical=spent,trace=trace)

class Conditional:
    def __init__(self,base,scope,word,p):
        self.old_ctx=scope
        self.body=tuple(word)
        self.terms=[t[:4] for t in p["aliases"]]
        self.branch=p["branch"]
        # Evaluation executes the exact declared expression; the original A predictor is unchanged.
        self.base=SimpleNamespace(rep=(*base.rep,*(tuple(t[:3]) for t in self.terms)),predictor=base.predictor)
        self.entries=(scope,self.terms,self.branch)
        self.signature=hashlib.sha256(json.dumps([base.identity,scope,word,self.terms,self.branch],
                           ensure_ascii=True,separators=(",",":")).encode("ascii")).hexdigest()
    def get(self,k):
        n=len(self.old_ctx)
        if k[:n]!=self.old_ctx:return ()
        return self.body if all(bit^t[-1]==self.branch for bit,t in zip(k[n:],self.terms)) else ()

def case(offset):
    seed=C["seed_start"]+offset
    if L.F.BANK is None:L.F.BANK=L.F.W.P.W.MapBank(L.F.W.P.MAPS)
    a,entries=L.load_parent(offset);scope,past,num=old_facts(offset,a.identity,entries)
    z=dict(seed=seed,original=a.identity,rep=a.rep,scope=scope,conflicting_scopes=num,past=past,eligible=bool(scope))
    if not scope:return z
    word=next(t["program"] for t in entries if tuple(t["ctx"])==scope)
    test=C["training_pool"]
    trials,pool=collect(seed,a,scope,word,"train",test["episode_start"],test["attempts"],test["max_matches"])
    z.update(word=word,planned_prefixes=trials,public_tickets=[e for r,e in pool.values()],methods={})
    call=lambda x:probed(x,pool)
    A=L.F.make_controller(a,[]);actors={"A":A};frozen={}
    for m in METHODS:
        v,belief=inquiry(m,past,z["public_tickets"],call,C["waves"],C["trials_per_wave"])
        z["methods"][m]=v;frozen[m]=belief
        actors[m]=Conditional(a,scope,word,v["proposal"]) if v["proposal"] is not None else A
    r=C["whole"]
    def panel(lead,start,n,roles,held=False):
        results=[]
        for j in range(n):
            i=start+(2*j if held else j);root=L.F.fresh(seed,lead,i)
            results.append(dict(id=i,map=int(root[0].map_id),result={m:L.F.run(root,actors[m],r["horizon"])[0] for m in roles}))
        return results
    trial=panel("train",r["train_start"],r["training_episodes"],r["validation_roles"])
    kept={}
    for m in METHODS:
        both=[v for k in trial for v in L.F.task_delta(k["result"]["A"],k["result"][m])]
        kept[m]=1 in both and -1 not in both
        actors[m+"_kept"]=actors[m] if kept[m] else A
    whole=panel("v261-assembled-hold",r["held_odd"],r["held_episodes"],r["held_roles"],True)
    z.update(validation=trial,retained=kept,actual_ids={m:v.signature for m,v in actors.items()},held=whole)
    # No observation, terminal result, or feature from this independent set was used for planning.
    c=C["readout_pool"]
    prefix,bank=collect(seed,a,scope,word,c["map_phase"],c["start_odd"],c["attempts"],c["max_matches"],True)
    result=[]
    for i,(_,o) in bank.items():
        forecasts={m:frozen[m].score(o,unseen=True) for m in METHODS}
        answer=probed(i,bank);allowed={}
        for m in METHODS:
            h=z["methods"][m]["proposal"]
            bits=[evaluate(w[:4],o["atoms"]) for w in h["aliases"]] if h is not None else []
            allowed[m]=bool(bits and all(b==h["branch"] for b in bits))
        result.append(dict(predictions=forecasts,witness=answer,allowed=allowed))
    z.update(held_probe_prefixes=prefix,held_probes=result)
    return z
