"""Read back actual records without importing the learner or simulation."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from math import log,isclose
from pathlib import Path
import csv,gzip,json,hashlib
import numpy as np

P=Path(__file__).resolve().parent;D=P/"run1";O=P/"analysis2"
C=json.loads((P/"contract.json").read_bytes())
F=tuple((i,-1) for i in range(10))+tuple(p for group in ((0,1,2),(4,5,8),(6,7)) for p in combinations(group,2))
SCALES=np.array([20,21,21,10,9,9,21,21,8,10.])

def d(a,b):return [int(q)-int(p) for p,q in zip(a["req"],b["req"])]
def label(v):return 0 if min(v)==-1 else 2 if max(v)==1 else 1
def sign(p):return p[2]>p[0]
def val(o,ij):i,j=ij;return o["atoms"][i]-(o["atoms"][j] if j>=0 else 0)
def key(o,rep):return (o["x"],*(val(o,e[:2])*2<=e[-1] for e in rep))
def close(a,b):return isclose(a,b,abs_tol=1e-10,rel_tol=1e-10)

def model(data,rep,rich=False):
    cells=defaultdict(Counter);tot=Counter(e["label"] for e in data)
    for e in data:cells[key(e["obs"],rep)][e["label"]]+=1
    if rich:
        b=np.array([e["obs"]["x"] for e in data])
        ham=np.array([v.bit_count()/5 for v in range(32)])
        at=np.asarray([e["obs"]["atoms"] for e in data])/SCALES
    def run(o,excluded=None):
        if rich:
            scores=abs(at-o["atoms"]/SCALES).mean(1)+ham[b^o["x"]]
            rows=np.argsort(scores,kind="stable")[:8];c=Counter(data[i]["label"] for i in rows)
        else:c=cells[key(o,rep)]
        n=sum(c.values());k=len(data)-n
        q=[(tot[i]-c[i]+1)/(k+3) for i in range(3)]
        if excluded is not None:return (c[excluded]-1+2*q[excluded])/(n+1)
        return [(c[i]+2*q[i])/(n+2) for i in range(3)]
    return run

def loo(data,rep):
    pred=model(data,rep)
    return sum(log(pred(e["obs"],e["label"])) for e in data)

def candidates(data,rep):
    idx=defaultdict(lambda:[[],[]])
    for e in data:
        if e["label"]!=1:idx[key(e["obs"],rep)][e["label"]//2].append(e)
    pairs=0;choices={}
    for x,y in idx.values():
        for low in x:
            for high in y:
                pairs+=1
                for j in F:
                    v=val(low["obs"],j);w=val(high["obs"],j);z=(*j,v+w)
                    if v!=w and list(z) not in rep:choices.setdefault(z,[low["id"],high["id"]])
    return choices,pairs

def check_candidate(logrec,data,rep):
    cs,n=candidates(data,rep)
    assert len(cs)==logrec["candidates"] and n==logrec["witnesses"]
    assert close(loo(data,rep),logrec["reference_loo"])
    ts=logrec["trial"]
    if not cs:assert ts is None;return
    def f(v):return loo(data,[*rep,v])
    assert tuple(ts) in cs
    row={e["id"]:e for e in data}
    harm,helped=(row[i] for i in logrec["source"])
    assert (harm["label"],helped["label"])==(0,2) and key(harm["obs"],rep)==key(helped["obs"],rep)
    a,b=val(harm["obs"],ts[:2]),val(helped["obs"],ts[:2])
    assert a!=b and a+b==ts[2]
    assert close(f(ts),logrec["trial_loo"]) and close(f(ts),max(f(v) for v in cs))

def check_trail(result,n):
    t=result["trace"];assert 0<len(t)==result["steps"]<=n
    assert not any(any(z[-2:]) for z in t[:-1])
    assert result["captured"]==t[-1][-2]
    assert result["got"]==sum(u[3] for u in t)
    assert result["req"]==[not result["captured"] and (len(t)==n or t[-1][-1]),result["got"]>0]

def check_pair(e,start):
    assert e["id"]==start["id"] and not start["terminal"] and e["obs"]==start["obs"]
    for j,k in enumerate(("p","q")):
        check_trail(e[k],20)
        assert e[k]["trace"][0][0]==e["obs"]["go"][j] and all(z[0]<8 for z in e[k]["trace"][1:])
    assert e["delta"]==d(e["p"],e["q"]) and e["label"]==label(e["delta"])

def verify(path):
    with gzip.open(path,"rt",encoding="utf8") as f:z=json.load(f)
    seed=z["seed"];st=z["starts"];ret=z["retention"];aa=z["actors"]
    for i,s in enumerate(st):
        assert i==s["id"] and s["at"]==len(s["prefix"])<=4*(i%8) and 90101<=s["map"]<=90108
        assert s["terminal"]==bool(s["prefix"] and any(s["prefix"][-1][-2:]))
        if not s["terminal"]:assert s["at"]==4*(i%8) and s["obs"]["go"][0]<8<=s["obs"]["go"][1]
    counter=Counter(seeds=1,prefix_attempts=len(st),prefix_steps=sum(v["at"] for v in st),terminal_prefixes=sum(v["terminal"] for v in st))
    alive=[x["id"] for x in st if not x["terminal"]];assert [e["id"] for e in z["warm"]]==alive[:22]
    now=list(z["warm"]);todo=alive[len(now):]
    for e in now:check_pair(e,st[e["id"]])
    counter["warm_pairs"]=len(now);counter["warm_steps"]=sum(e[k]["steps"] for e in now for k in ("p","q"))
    tie={x:i for i,x in enumerate(z["priority"])};assert set(tie)==set(todo)
    rr=[];main=[];retro=[]
    for t,w in enumerate(z["waves"]):
        assert w["wave"]==t and w["reference"]==main and w["retro_reference"]==retro
        nm=w["prospective_nomination"];rm=w["retro_nomination"]
        check_candidate(nm,now,main);check_candidate(rm,now,retro)
        alt=main if nm["trial"] is None else main+[nm["trial"]]
        assert alt==w["candidate"]
        p0,p1=model(now,main),model(now,alt)
        by=Counter(e["obs"]["x"] for e in now);sc={}
        for i in todo:
            o=st[i]["obs"];a,b=p0(o),p1(o);sc[i]=(sign(a)!=sign(b),sum(abs(x-y) for x,y in zip(a,b))/2,-by[o["x"]],-tie[i])
        order=sorted(todo,key=sc.get,reverse=True)
        got=w["outcomes"];ids=[v["id"] for v in got]
        assert len(ids)==min(8,len(todo)) and len(set(ids))==len(ids)
        # Within floating equality at the sorting boundary, ranks are equivalent.
        for i,j in zip(ids,order):
            assert sc[i][0]==sc[j][0] and close(sc[i][1],sc[j][1])
        gain=0.;ac=0
        for e in got:
            check_pair(e,st[e["id"]])
            a,b=p0(e["obs"]),p1(e["obs"]);y=e["label"]
            assert all(close(x,y) for x,y in zip(a,e["p_ref"])) and all(close(x,y) for x,y in zip(b,e["p_new"]))
            assert e["action_disagreement"]==(sign(a)!=sign(b)) and close(e["tv"],sc[e["id"]][1])
            gain+=log(b[y])-log(a[y]);ac+=e["action_disagreement"]
        assert close(gain,w["log_gain"])
        if nm["trial"] is not None and gain>0:main=alt;assert w["adopted"]
        else:assert not w["adopted"]
        if rm["trial"] is not None and rm["trial_loo"]>rm["reference_loo"]:retro=retro+[rm["trial"]]
        assert w["after"]==main and w["retro_after"]==retro
        rr.append(dict(seed=seed,wave=t,candidate=nm["trial"],collisions=nm["witnesses"],possible=nm["candidates"],pros_gain=gain,
            retro_gain=nm.get("trial_loo",nm["reference_loo"])-nm["reference_loo"],kept=w["adopted"],pairs=len(got),different_actions=ac))
        counter["prospective_pairs"]+=len(got)
        counter["prospective_steps"]+=sum(e[k]["steps"] for e in got for k in ("p","q"))
        todo=[i for i in todo if i not in ids];now.extend(got)
    source=[[e["id"],e["obs"]["x"],e["obs"]["atoms"],e["label"]] for e in now]
    assert aa["proposal"]["representation"]==main and aa["retro"]["representation"]==retro
    vmodels={}
    for role,s in aa.items():
        kind,rep=s["kind"],s["representation"]
        sig=json.dumps([kind,rep,source if kind!="walk" else []],sort_keys=True,separators=(",",":"))
        assert s["digest"]==hashlib.sha256(sig.encode("ascii")).hexdigest()
        vmodels[role]=model(now,rep,rich=kind=="rich") if kind!="walk" else None
    m=[];yes=[];no=[];calls=0
    for phase in ("trial","held"):
        for e in z[phase]:
            assert 90101<=e["map"]<=90108 if phase=="trial" else 90109<=e["map"]<=90112
            byactor={};a=e["arms"]
            assert len(set(tuple(v["initial"]) for v in a.values()))==1
            for role,r in a.items():
                check_trail(r,C["whole"]["horizon"])
                assert r["actor"]==aa[role]["digest"]
                if r["actor"] in byactor:assert byactor[r["actor"]]==r
                else:byactor[r["actor"]]=r
                model0=vmodels[role];seen={x["t"]:x for x in r["decisions"]};cool=0
                for i,v in enumerate(r["trace"]):
                    choose=not cool and model0 is not None
                    assert (i in seen)==choose
                    if choose:
                        o=seen[i];pr=model0(o["obs"]);k=int(sign(pr))
                        assert o["side"]==k and all(close(x,y) for x,y in zip(o["p"],pr)) and v[0]==o["obs"]["go"][k]
                        calls+=1
                    if v[0]>=8:assert not cool;cool=32
                    cool=max(0,cool-1)
                dd=d(a["coarse"],r)
                m.append(dict(seed=seed,phase=phase,episode=e["id"],map=e["map"],role=role,
                   survive=r["req"][0],any_pick=r["req"][1],got=r["got"],steps=r["steps"],flashes=sum(v[0]>=8 for v in r["trace"]),
                   decisions=len(r["decisions"]),changed_trace=r["trace"]!=a["coarse"]["trace"],survival_delta=dd[0],pickup_delta=dd[1]))
                counter[phase+"_rollouts"]+=1;counter[phase+"_steps"]+=r["steps"]
            if phase=="trial":
                chosen=d(a["coarse"],a["proposal"])
                yes.extend([[e["id"],j] for j,h in enumerate(chosen) if h>0]);no.extend([[e["id"],j] for j,h in enumerate(chosen) if h<0])
    assert ret["repairs"]==yes and ret["harm"]==no and ret["adopted"]==bool(yes and not no)
    assert aa["retained"]==aa["proposal" if ret["adopted"] else "coarse"] and ret["exact"]==aa["retained"]["digest"]
    return counter,rr,m,dict(seed=seed,proposal_bits=len(main),retro_bits=len(retro),retained=ret["adopted"],needed=len(yes),broke=len(no)),calls

def main():
    O.mkdir();paths=sorted((D/"data").glob("*.gz"));tot=Counter();waves=[];actors=[];held=[];checks=0
    with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
        for c,w,m,a,n in pool.map(verify,paths,chunksize=1):
            tot.update(c);waves+=w;held+=m;actors.append(a);checks+=n
    native=json.loads((D/"native.json").read_bytes());assert tot==native["steps"]
    for p,v in json.loads((D/"start.json").read_bytes())["inputs"].items():
        with Path(p).open("rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()==v
    for n,rows in (("representations",waves),("whole",held),("persisted",actors)):
        with (O/f"{n}.csv").open("x",encoding="utf8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    keys=list(dict.fromkeys((r["phase"],r["role"]) for r in held));s={};checks_out=dict(
        seeds=len(paths),action_forecasts_checked=checks,actual_paired_executions=tot["warm_pairs"]+tot["prospective_pairs"],whole_traces=len(held))
    for h,a in keys:
        v=[r for r in held if r["phase"]==h and r["role"]==a]
        item={k:sum(e[k] for e in v) for k in ("survive","any_pick","got","steps","flashes","decisions","changed_trace")}
        item.update(cases=len(v),survival_saves=sum(r["survival_delta"]>0 for r in v),survival_losses=sum(r["survival_delta"]<0 for r in v),
                    extra_pick=sum(r["pickup_delta"]>0 for r in v),lost_pick=sum(r["pickup_delta"]<0 for r in v))
        s.setdefault(h,{})[a]=item
    with (O/"summary.json").open("x",encoding="utf8") as f:
        json.dump(dict(checks=checks_out,cost=tot,actors=s),f,indent=2)
    print(json.dumps(checks_out))
if __name__=="__main__":main()
