"""Stored review: raw obligations independently; reconstruct structural search without simulator calls."""
from collections import Counter,defaultdict
from math import isclose,log
from pathlib import Path
from itertools import product
import gzip,hashlib,json,random
from learner import C,ARMS,CHASE_TERMS,Bank

HERE=Path(__file__).resolve().parent
H=C["chase"]["horizon"]
OLD=HERE.parent/"contrast_design_v261"
TERM=[(i,-1) for i in range(C["relay"]["dimensions"])]

def show(x):
    return json.loads(json.dumps(x,allow_nan=False))
def cfile(p):
    with gzip.open(p,"rt",encoding="utf8") as f:return json.load(f)
def load(p):
    return json.loads(p.read_bytes())
def assert_close(a,b):
    assert len(a)==len(b) and all(isclose(x,y,rel_tol=1e-10,abs_tol=1e-11) for x,y in zip(a,b))
def sign(d):
    return 0 if -1 in d else 2 if 1 in d else 1
def dlt(a,b):
    return [int(y)-int(x) for x,y in zip(a,b)]

def pre(d, cap):
    n=load(d/"native.json");start=load(d/"start.json")
    assert n["exit"]==n["optimizer_steps"]==0
    assert n["input_files"]==len(start["input_sha"])
    for f,h in start["input_sha"].items():
        with Path(f).open("rb") as q:assert hashlib.file_digest(q,"sha256").hexdigest()==h
    return n

def pred(code,o):
    if code[0]==0:
        _,i,j,t=code
        return int(2*(o[i]-o[j] if j>=0 else o[i])<=t)
    _,b,a,c=code
    return int(b&(1<<(pred(a,o)+2*pred(c,o)))!=0)

def in_scope(p,x):
    return bool(p and all((pred(t,x)^swap)==p["branch"] for t,swap in p["aliases"]))

def posterior_records(z,terms):
    out={}
    for m,spec in z["methods"].items():
        past=z["past"];menu=z["menu"];h={f["id"]:f for f in past};t=len(past)
        book=Bank(past,menu,terms,m!="literal_active")
        for j,q in enumerate(spec["journal"]):
            f=q["fact"];assert f["id"]==q["ticket"] and f["id"] not in h
            assert sign(f["delta"])==f["y"]
            test,ld=book.ask(f["id"] if m=="growth_yoked" else None)
            assert test["ticket"]==f["id"] and isclose(q["information"],test["information"],abs_tol=1e-10)
            assert_close(q["prior"],test["prior"])
            d=book.observe(f,ld);assert show(d)==q["revision"]
            h[f["id"]]=f
        if m=="growth_yoked":
            assert [j["fact"] for j in spec["journal"]]==[j["fact"] for j in z["methods"]["literal_active"]["journal"]]
        assert spec["partitions"]==len(book.groups)
        p=spec["proposal"];assert show(book.proposal())==p and show(book.hint())==spec["leading"]
        if p:
            for code,size,pr in p["proof"]:
                f,g=map(h.__getitem__,pr[1:3])
                assert {f["y"],g["y"]}=={0,2}
                assert pred(code,f["atoms"])!=pred(code,g["atoms"])
                if code[0]:
                    assert pr[0]=="counterexample" and size>=3 and pr[2] not in {a["id"] for a in past}
                    assert pred(pr[3],f["atoms"])==pred(pr[3],g["atoms"])
                    assert pr[5][f["y"]]>pr[5][g["y"]]
                else:
                    assert pr[0]=="witness" and size==1
                    _,i,j,k=code
                    assert k==sum(x["atoms"][i]-(x["atoms"][j] if j>=0 else 0) for x in (f,g))
        out[m]=book
    return out

def adds(s,arm,z):
    p=z["methods"][arm]["proposal"];j=z["methods"][arm]["journal"]
    s.update(cases=1,proposal=int(p is not None),compound=int(p is not None and p["size"]>1),
        retained=int(z["kept"][arm]),retained_compound=int(z["kept"][arm] and p["size"]>1),
        structural_edits=sum(i["revision"]["novel_partitions"] for i in j),experienced_pairs=len(j))
def finish(s,prefix,delta,action):
    s.update({prefix+"_runs":1,prefix+"_uses":int(bool(action)),
              prefix+"_repairs":int(sign(delta)==2),prefix+"_harms":int(sign(delta)==0)})

def trace(xs,limit):
    assert 0<len(xs)<=limit and not any(r[-1] or r[-2] for r in xs[:-1])
    assert len(xs)==limit or xs[-1][-1] or xs[-1][-2]

def chase(z,stats):
    count=Counter(cases=1,eligible=int(z["eligible"]))
    if not z["eligible"]:return count,None
    archive=cfile(OLD/"run1"/"data"/f'{z["archive"]}.json.gz')
    assert archive["original"]==z["source"] and archive["scope"]==z["scope"] and archive["word"]==z["macro"]
    warm=archive["past"]+[
        dict(e["receipt"],id="v261/"+e["ticket"]) for w in archive["methods"]["top_individual"]["journal"] for e in w["trials"]]
    assert z["past"]==[{k:e[k] for k in ("id","atoms","delta","y")} for e in warm]
    book=posterior_records(z,CHASE_TERMS)
    spec=z["methods"];count.update(past=len(warm),practice_options=len(z["menu"]))
    prefix={}
    for mode in ("practice_prefix","validation_prefix","held_prefix"):
        rows=z[mode]
        prefix[mode]={str(r["id"]):r for r in rows if r["obs"] is not None}
        count[mode]=len(rows);count[mode+"_steps"]=sum(len(r["trace"]) for r in rows)
    assert z["menu"]==[dict(id=k,atoms=r["obs"]["atoms"]) for k,r in prefix["practice_prefix"].items()]
    def pair(q,base):
        t=q["trace"];b=base["trace"]
        assert t["at"]==len(b) and t["already"]==any(r[3]>0 for r in b)
        assert t["id"]==base["id"] and t["ctx"]==z["scope"] and t["script"]==z["macro"]
        assert base["obs"]["atoms"]==q["atoms"] and t["age"]==max(len(t[k]) for k in ("A","Q"))
        ends=[]
        for role in ("A","Q"):
            s=t[role];trace(s,H-t["at"]);ends.append([not s[-1][-2],t["already"] or any(a[3]>0 for a in s)])
        assert dlt(*ends)==q["delta"] and sign(q["delta"])==q["y"]
        cost=len(t["A"])+len(t["Q"]);assert cost==q["physical"]
        return cost
    for m in ARMS:
        adds(stats[m],m,z)
        paid=z["practice_raw"][m];a=spec[m]["journal"]
        if m=="growth_yoked":assert not paid
        else:
            assert len(a)==len(paid)<=C["practice"]["chase_pairs"]
            for e,q in zip(a,paid,strict=True):assert e["fact"]=={k:q[k] for k in e["fact"]}
        count[m+"_pairs"]=len(paid)
        count[m+"_steps"]=sum(pair(q,prefix["practice_prefix"][q["id"]]) for q in paid)
        if m=="growth_active":
            core=[i["ticket"] for i in spec["literal_active"]["journal"]]
            growth=[i["ticket"] for i in a]
            stats[m].update(different_order=int(core!=growth),different_set=int(set(core)!=set(growth)))
    effects=defaultdict(list);cases=[]
    for phase in ("validation","held"):
        for mode in ("normal","focal"):
            for e in z[phase][mode]:
                at=e.get("at",0);earlier=e.get("picked_prior",False)
                if mode=="focal":
                    b=prefix[phase+"_prefix"][str(e["ticket"])]
                    assert at==len(b["trace"]) and earlier==any(a[3] for a in b["trace"])
                base=e["results"]["A"]
                for r,v in e["results"].items():
                    path=v["trace"];assert v["actor"]==z["actors"][r] and v["steps"]==len(path)
                    assert v["initial"]==base["initial"]
                    trace(path,H-at);got=sum(p[3] for p in path)
                    assert v["req"]==[not path[-1][-2],bool(got or earlier)]
                    assert v["got"]==got and v["captured"]==path[-1][-2]
                    m=r.removesuffix("_kept")
                    p=spec[m]["proposal"] if m in ARMS and (r==m or z["kept"][m]) else None
                    d=dlt(base["req"],v["req"]);slots={}
                    if p:
                        sig=hashlib.sha256(json.dumps([z["source"],z["scope"],z["macro"],[p["branch"],p["aliases"]]],
                                                      separators=(",",":")).encode("ascii")).hexdigest()
                        assert v["actor"]==sig
                    else:assert v["actor"]==z["source"]
                    for t in v["edits"]:
                        assert t["ctx"][:len(z["scope"])]==z["scope"]
                        assert in_scope(p,t["obs"]["atoms"]) and t["plan"]==z["macro"]
                        slots.update({t["t"]+i:n for i,n in enumerate(t["plan"]) if t["t"]+i<len(path)})
                    assert slots=={i:n for i,n,_ in v["forced_slots"]}
                    assert all(path[i][0]==(b%8+n%8)%8+8*(n//8) for i,n,b in v["forced_slots"])
                    count[phase+"_"+mode+"_runs"]+=1;count[phase+"_"+mode+"_steps"]+=len(path)
                    if r=="A":continue
                    if phase=="validation":effects[m]+=d
                    else:finish(stats[m],mode+("_kept" if m!=r else "_proposed"),d,v["edits"])
                    if p and p["size"]>1 and v["edits"] and z["kept"].get(m):
                        cases.append(dict(phase=phase,mode=mode,actor=r,ticket=e["ticket"],at=at,
                                           baseline=base["req"],result=v["req"],edit=v["edits"][0]))
    for m in ARMS:
        assert z["kept"][m]==(spec[m]["proposal"] is not None and 1 in effects[m] and -1 not in effects[m])
    assert [w["single"]["id"] for w in z["single_held"]]==list(prefix["held_prefix"])
    for w in z["single_held"]:
        q=w["single"];count.update(held_single_pairs=1,held_single_steps=pair(q,prefix["held_prefix"][q["id"]]))
        for m in ARMS:
            a=book[m].forecast(q["atoms"])
            assert_close(w["expected"][m],a);assert w["scope"][m]==in_scope(spec[m]["proposal"],q["atoms"])
            stats[m]["logloss"]-=log(a[q["y"]])
            if w["scope"][m]:stats[m][["marginal_harm","marginal_neutral","marginal_help"][q["y"]]]+=1
    return count,(dict(seed=z["seed"],events=cases,proposal={m:spec[m]["proposal"] for m in ARMS if z["kept"][m]}) if cases else None)

def relay(z,stats):
    d=z["domain"];seed=z["seed"];fam=z["family"];spec=z["methods"]
    k=C["relay"];bits=k["dimensions"];total=1<<bits
    assert sorted(sum(d.values(),[]))==list(range(total))
    f=random.Random(seed^0x263C00);permuted=list(range(1,total-1));f.shuffle(permuted)
    assert d["warm"]==[0,total-1,*permuted[:k["warm"]-2]]
    assert sum(list(d.values())[1:],[])==permuted[k["warm"]-2:]
    i,j,l=random.Random(seed^0x51A19B).sample(range(bits),3)
    assert z["external"]["features"]==[i,j,l]
    def vis(x):return [(x>>t)&1 for t in range(bits)]
    def pos(x,t):
        a,b,c=[vis(x)[r] for r in (i,j,l)]
        return {"single":a,"selector":b if a else c,"parity":a^b^c,"latent":a^t}[fam]
    tally=Counter(cases=1);refs={}
    def whole(row,x,phase,move,context=None):
        if context is None:context=random.Random((seed<<14)^(phase<<7)^x).randrange(2)
        g=(seed+13*x+phase)%5
        assert len(row)==3
        for scope,r in enumerate(row):
            q=g if scope==1 else (g+move-pos(x,context))%5
            assert r==[tally["invocations"],2*x+context,scope,g,q,0,move]
            tally.update(invocations=1,stages=2 if scope==0 else 1)
        return [r[4]==g for r in row]
    def pair(row,fact,x,phase,context=None):
        assert row["x"]==x and row["phase"]==phase and row["ticket"]==fact["id"]
        d=dlt(*(whole(r,x,phase,a,context) for a,r in enumerate(row["raw"])))
        assert fact["atoms"]==vis(x) and fact["delta"]==d and fact["y"]==sign(d)
    for n,(row,fact,x) in enumerate(zip(z["warm_raw"],z["past"],d["warm"],strict=True)):pair(row,fact,x,21+n)
    assert z["menu"]==[dict(id=f"practice/{x:03}",atoms=vis(x)) for x in d["practice"]]
    for m in ARMS:
        js=spec[m]["journal"];raw=z["actual"][m];adds(stats[m],m,z)
        assert len(js)==C["practice"]["relay_pairs"]
        if m=="growth_yoked":assert not raw;continue
        for e,row in zip(js,raw,strict=True):
            x=int(e["ticket"].split("/")[1]);assert x in d["practice"];pair(row,e["fact"],x,51)
    books=posterior_records(z,TERM)
    for m in ARMS:
        if fam!="latent":
            # Retrospective mechanism check, not another contender or guidance to specification search.
            def pack(x):return sum(v<<q for q,v in enumerate(x))
            t=[(pack(o["atoms"]),o["y"]//2) for o in books[m].hist]
            exact=[(b,v) for b,v in product(range(2),range(total)) if
                   all(((v&x).bit_count()%2)^b==y for x,y in t)]
            stats[m].update(affine_possible=int(bool(exact)),affine_unique=int(len(exact)==1))
            book=books[m];mask=sum(pos(pack(o),0)<<k for k,o in enumerate(book.obs))
            if mask&1:mask=book.full^mask
            stats[m].update(true_partition_generated=int(mask in book.groups),
                can_reach_gated_depth2=int(max(z[0] for z in book.groups.values())>=5))
    effects=defaultdict(list);allheld=[]
    for phase,n in (("validation",71),("held",91)):
        h=z[phase]
        keys=[(x,ctx) for x in d[phase] for ctx in ((0,1) if phase=="held" and fam=="latent" else (None,))]
        assert [(w["x"],w["context"]) for w in h]==keys
        for w in h:
            x=w["x"];ctx=w["context"]
            for p,r in w["results"].items():
                who=p.removesuffix("_kept")
                proposal=spec[who]["proposal"] if who in ARMS and (p==who or z["kept"][who]) else None
                action=int(in_scope(proposal,vis(x)))
                states=whole(r,x,n,action,ctx)
                if p=="A":a=states;continue
                dp=dlt(a,states)
                if phase=="validation":effects[who]+=dp
                else:finish(stats[who],"kept" if p!=who else "proposed",dp,action)
    for m in ARMS:assert z["kept"][m]==(spec[m]["proposal"] is not None and 1 in effects[m] and -1 not in effects[m])
    for o in z["marginal"]:
        q=o["fact"];p=o["practice"];ctx=q["id"].split("/")[-1]
        pair(p,q,p["x"],91,None if ctx=="None" else int(ctx))
        for m in ARMS:
            pred=books[m].forecast(q["atoms"]);assert_close(o["prediction"][m],pred)
            assert o["applies"][m]==in_scope(spec[m]["proposal"],q["atoms"])
            stats[m]["logloss"]-=log(pred[q["y"]])
    assert {u:z["external"][u] for u in ("invocations","stages")}=={u:tally[u] for u in ("invocations","stages")}
    new={m:spec[m]["proposal"] for m in ARMS if z["kept"][m] and spec[m]["proposal"]["size"]>1}
    example=dict(seed=seed,family=fam,features=[i,j,l],proposals=new,held=z["held"]) if new else None
    return tally,example

def main():
    A=HERE/"chase_run1";B=HERE/"relay_run1";a=pre(A,C["chase"]["max_steps"]);b=pre(B,C["relay"]["cap_invocations"])
    chase_by={m:Counter() for m in ARMS};relay_by=defaultdict(lambda:{m:Counter() for m in ARMS})
    p,q=Counter(),Counter();examples={};centers=[]
    for n in range(C["chase"]["n"]):
        seed=C["chase"]["seed_start"]+n;z=cfile(A/"data"/f"{seed}.json.gz");assert z["seed"]==seed
        s,e=chase(z,chase_by);p.update(s)
        if e:centers.append(e)
    assert p==Counter(a["counts"]) and sum(v for k,v in p.items() if k.endswith("_steps"))==a["environment_steps"]
    order=product(range(C["relay"]["base_seeds"]),C["relay"]["families"])
    with gzip.open(B/"cases.jsonl.gz","rt",encoding="utf8") as f:
        for row,(j,fam) in zip(f,order,strict=True):
            z=json.loads(row);assert (z["seed"],z["family"])==(j+C["relay"]["seed_start"],fam)
            s,e=relay(z,relay_by[fam]);q.update(s)
            if e and fam not in examples:examples[fam]=e
    assert q==Counter(b["counts"])
    out=HERE/"analysis1";out.mkdir()
    result=dict(chase=dict(native=a,by_arm=chase_by),relay=dict(native=b,by_family=relay_by),optimizer_steps=0)
    for name,val in (("summary",result),("cases",dict(chase=centers,relay=examples))):
        with (out/(name+".json")).open("x",encoding="utf8") as f:json.dump(val,f,indent=2,allow_nan=False)
    print(json.dumps({"chase":p,"relay":q,"selected_case_count":len(centers),"optimizer_steps":0},indent=2))
if __name__=="__main__":main()
