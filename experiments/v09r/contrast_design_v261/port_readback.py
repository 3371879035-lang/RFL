"""Independent readback for the externally editable task requests."""
from collections import Counter,defaultdict
from itertools import combinations
import gzip,json,random
from readback import METHODS,pins,dialogue,bit,sign

A,Q=(0,0),(0,1)
TERMS=[(i,-1) for i in range(4)]

def atoms(x):return [(x>>i)&1 for i in range(4)]+[0]*6

def check_world(v,C,report):
    seed,w=v["seed"],v["world"];e=v["external"]
    i,j,k,_=random.Random(seed).sample(range(4),4)
    assert (i,j,k)==(e["driver"],e["partner"],e["third"])
    lock=w=="locked";parity=w=="out_of_language";t=[i,j,k] if parity else [i]
    spent=Counter()
    def legal(x,tier):return not lock or tier=="unlock" or atoms(x)[i]==atoms(x)[j]
    def expected(x):return sum(atoms(x)[n] for n in t)%2
    def run(raw,x,goal,commands,tier):
        assert legal(x,tier) and len(raw)==3
        for scope,r in enumerate(raw):
            target=(goal if scope==1 else (goal+commands[1]-expected(x))%5)
            assert r==[spent["requests"],x,scope,goal,target,*commands]
            spent.update(requests=1,stages=2 if scope==0 else 1)
    def compare(q,x,g,tier):
        assert q["x"]==x and q["atoms"]==atoms(x)
        for role,p in (("A",A),("Q",Q)):run(q["raw"][role],x,g,p,tier)
        d=[int(b[4]==g)-int(a[4]==g) for a,b in zip(q["raw"]["A"],q["raw"]["Q"])]
        assert (d,sign(d))==(q["delta"],q["y"])
        return 6
    def rebuild(history,tier,scope,pool,limit=None):
        a,b=[next(r for r in history if r["y"]==y) for y in (0,2)]
        changes=[n for n in range(4) if a["atoms"][n]!=b["atoms"][n]]
        result=[]
        for d in range(1,len(changes)):
            for cs in combinations(changes,d):
                x=sum((b["atoms"][i] if i in cs else a["atoms"][i])<<i for i in range(4))
                if limit is not None and x not in limit:continue
                result.append(dict(id=f"{scope}/{x}",x=x,atoms=atoms(x),sources=[a["id"],b["id"]],
                                   copy=list(cs),authorized=legal(x,tier)))
        assert result==pool
    def verify(spec,past,raw,method,tier,off,waves):
        options=[r for r in raw if r["authorized"]]
        return dialogue(spec,method,past,options,TERMS,
                        lambda q,o:compare(q,o["x"],(off+o["x"])%5,tier),waves)
    def whole(bag,spec,world,seed,tier):
        rules={m:q["proposal"] for m,q in spec.items()}
        gates={};counts={m:Counter(seeds=1) for m in spec}
        bags={}
        for phase,off in (("validation",1301),("held",7809)):
            h=bag[phase];domain=[x for x in range(16) if legal(x,tier)]
            assert h["phase"]==phase and h["allowed_domain"]==domain
            expected_x=sorted(random.Random(seed+off).sample(domain,4)) if phase=="validation" else domain
            signs=defaultdict(list);assert [r["x"] for r in h["rows"]]==expected_x
            offered={"A":None,**rules}
            if phase=="held":offered.update({m+"_kept":r if gates[m] else None for m,r in rules.items()})
            for panel in h["rows"]:
                x=panel["x"];g=(seed+off+3*x)%5;assert panel["goal"]==g and list(panel["raw"])==list(offered)
                for m,r in offered.items():
                    pred=Q if r and all(bit(atoms(x),a)==r["branch"] for a in r["aliases"]) else A
                    raw=panel["raw"][m];run(raw,x,g,pred,tier)
                    if m=="A":continue
                    d=[int(a[4]==g)-int(b[4]==g) for a,b in zip(raw,panel["raw"]["A"])]
                    signs[m].extend(d)
                    if phase=="held":
                        k=m.removesuffix("_kept")
                        prefix="kept" if m.endswith("_kept") else "proposed"
                        counts[k].update({prefix+"_executed":int(pred==Q),prefix+"_helps":int(sign(d)==2),
                                          prefix+"_harms":int(sign(d)==0),prefix+"_opportunities":1})
            if phase=="validation":
                gates={m:r is not None and 1 in signs[m] and -1 not in signs[m] for m,r in rules.items()}
                assert gates==bag["kept"]
                bags.update(validation_x=expected_x,kept=gates)
            else:
                bags["held_repaired"]={k:m.copy() for k,m in counts.items()}
        assert [r["x"] for r in bag["held_pairs"]]==domain
        for q in bag["held_pairs"]:compare(q,q["x"],(seed+4407+q["x"])%5,tier)
        for m,r in rules.items():
            c=counts[m];c.update(retained=int(gates[m]),proposals=int(r is not None))
            if r is not None:
                fields={u[0] for u in r["aliases"]}
                c.update(twin_unresolved=int({i,j}<=fields) if lock else 0,
                         exact_projection=int(fields=={i}) if not parity else 0)
            report[world][m].update(c)
        return bags

    old=v["old"];assert [(q["id"],q["x"]) for q in old]==[(f"old/{n}",x) for n,x in enumerate((0,15,0,15))]
    for idx,q in enumerate(old):compare(q,q["x"],(seed+idx)%5,"original")
    pool=v["requests"];rebuild(old,"original","request",pool)
    for m,spec in v["methods"].items():assert verify(spec,old,pool,m,"original",seed+52,2)[0:2]==(6,36)
    base=whole(v["original"],v["methods"],w,seed,"original")
    assert len(v["follow"])==2*int(lock)
    follow={};closed_history=old+[r["receipt"] for a in v["methods"]["joint"]["journal"] for r in a["trials"]]
    if lock:
        for n,tier in (("stay_locked","original"),("unlocked","unlock")):
            f=v["follow"][n];requests=f["requests"];spec=f["method"]
            limit={r["x"] for r in pool if not r["authorized"]} if tier=="unlock" else None
            rebuild(closed_history,tier,n,requests,limit)
            assert verify(spec,closed_history,requests,"joint",tier,seed+1094,1)[0:2]==(3,18)
            cert=whole(f["whole"],{n:spec},"follow",seed+411,tier)
            g=spec["journal"][0]
            follow[n]=dict(inquiry=[(r["receipt"]["x"],r["receipt"]["delta"]) for r in g["trials"]],
                rule=spec["proposal"],prior=g["prior"],posterior=g["posterior"],whole=cert)
    assert {k:e[k] for k in spent}==dict(spent)
    return spent,dict(seed=seed,world=w,external=e,whole=base,follow=follow,old_effect=[r["delta"] for r in old],
                proposals={m:s["proposal"] for m,s in v["methods"].items()})

def every_world(p):
    c=json.loads((p/"contract.json").read_bytes());d=p/"run1"
    native=json.loads((d/"native.json").read_bytes())
    assert native["exit"]==native["optimizer_steps"]==0
    n=pins(d);results=defaultdict(lambda:defaultdict(Counter));spent=Counter();examples={}
    schedule=[(c["start"]+i,w) for i in range(c["base_seeds"]) for w in c["worlds"]]
    with gzip.open(d/"cases.jsonl.gz","rt",encoding="utf8") as f:
        for line,(seed,w) in zip(f,schedule,strict=True):
            z=json.loads(line);assert (z["seed"],z["world"])==(seed,w)
            tools,example=check_world(z,c,results);spent.update(tools);spent.update(cases=1)
            if w!="out_of_language" or example["whole"]["kept"]["joint"]:
                examples.setdefault(w,example)
    assert spent==Counter(native["counts"])
    return dict(counts=spent,inputs=n,results=results),examples
