"""Archived evidence readback. No simulator calls: independent trajectory math and saved-fit replay."""
from collections import Counter,defaultdict
from importlib.util import spec_from_file_location,module_from_spec
from math import log
from pathlib import Path
import gzip,hashlib,json
from transport import C,ARMS,V264,run,forecast

HERE=Path(__file__).resolve().parent
s=spec_from_file_location("read_v264_public",V264/"audit.py")
V=module_from_spec(s);s.loader.exec_module(V)

def read(p):
    with gzip.open(p,"rt",encoding="utf8") as f:return json.load(f)
def load(p):return json.loads(p.read_bytes())
def identical(a,b):return json.loads(json.dumps(a,allow_nan=False))==b
def verify_sha(p,h):
    with Path(p).open("rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()==h
def benefit(a,b):return [int(v)-int(u) for u,v in zip(a["req"],b["req"])]

def examine(z,groups):
    n=Counter(cases=1,eligible=int(z["eligible"]))
    if not z["eligible"]:return n,None,None
    prior=read(V264/"run1/data"/f'{z["archive"]}.json.gz')
    assert all(z[k]==prior[k] for k in ("source","scope","rep","macro"))
    assert z["prior"]==prior["warm"]+[r["fact"] for r in prior["methods"]["wide_active"]["journal"]]
    n.update(old_actual_facts=len(z["prior"]),options=len(z["cards"]))
    useful={}
    for k in ("train","validation_capture","held_capture"):
        c=z[k];roots={str(p["id"]):p for p in c["prefix"] if p["obs"] is not None};m={}
        for r in c["exposures"]:
            ancestor=roots[r["parent"]];poly=ancestor["trace"][:]
            if r["step"] is not None:
                poly.append(r["step"]);assert r["step"][0]==int(r["id"].split("/")[-1])
            else:assert r["id"].endswith("/base")
            assert r["at"]==len(poly)
            if "atoms" in r:
                assert r["atoms"][10:]==V.values(r["public"]) and r["atoms"][130]==len(poly)
                m[r["id"]]=(r,poly)
        assert c["root"]=={k:v["parent"] for k,(v,_) in m.items()}
        n.update({k+"_prefix_steps":sum(len(v["trace"]) for v in c["prefix"]),
                  k+"_prelude_steps":sum(r["step"] is not None for r in c["exposures"]),
                  k+"_inventory":len(m)})
        useful[k]=m
    u=useful["train"];roots={**prior["train"]["root"],**z["train"]["root"]}
    assert z["menu"]==[dict(id=k,atoms=r["atoms"]) for k,(r,_) in u.items()]
    def paired(q,view):
        t=q["trace"];base,poly=useful[view][q["id"]];at=t["at"]
        assert t["id"]==q["id"] and q["atoms"]==base["atoms"]
        assert t["script"]==z["macro"] and t["ctx"]==z["scope"] and base["at"]==at
        earlier=any(p[3] for p in poly);assert t["already"]==earlier
        raw=[]
        for r in ("A","Q"):
            p=t[r];V.physical(p,128-at);raw.append([not p[-1][-2],earlier or any(a[3] for a in p)])
        d=V.difference(*raw)
        assert d==q["delta"] and q["physical"]==len(t["A"])+len(t["Q"]) and V.kind(d)==q["y"]
        return q["physical"]
    def card(c,view):
        a,b=[useful[view][k][0] for k in c["ids"]]
        assert a["id"]<b["id"] and a["parent"]==b["parent"]==c["source"]
        assert a["step"] is not None and b["step"] is not None and a["step"][0]!=b["step"][0]
        assert a["at"]==b["at"]==c["clock"] and a["atoms"]!=b["atoms"]
        assert c["same_ten"]==(a["atoms"][:10]==b["atoms"][:10])
    def event(bundle,view):
        card(bundle["packet"],view);xs=bundle["physical"]
        assert [q["id"] for q in xs]==bundle["packet"]["ids"]
        assert bundle["facts"]==[{k:x[k] for k in ("id","atoms","delta","y")} for x in xs]
        return sum(paired(q,view) for q in xs)
    for v in z["cards"]:card(v,"train")
    n.update(warm_packets=len(z["warm"]),warm_steps=sum(event(w,"train") for w in z["warm"]))
    methods=z["methods"];models={};books={};example=None
    c=set(w["packet"]["source"] for w in z["warm"])
    assert len(c)==len(z["warm"])
    for m in ARMS:
        raw=z["receipts"][m];j=methods[m]["journal"];past=dict((r["id"],r) for r in z["prior"]);receipts={}
        for w in z["warm"]:past.update((q["id"],q) for q in w["facts"])
        for r in raw:receipts[r["id"]]={"id":r["id"],"atoms":r["atoms"],"delta":r["delta"],"y":r["y"]}
        n.update({m+"_pairs":len(raw),m+"_steps":sum(paired(r,"train") for r in raw)})
        s0=groups[m];p=methods[m]["proposal"];keep=z["kept"][m]
        s0.update(cases=1,proposals=int(bool(p)),sensor=int(methods[m]["uses_sensor"]),retained=int(keep),
                  retained_sensor=int(keep and methods[m]["uses_sensor"]),packets=len(j))
        used=set(c);reverse=sum(1 for g,h in zip(j,methods["joint_active"]["journal"]) if g["offer"]["packet"]!=h["offer"]["packet"])
        s0.update(changed_packets=reverse,paths_differ=int(reverse>0))
        other=methods["joint_active"]["journal"] if m.endswith("_yoked") else None
        if other is not None:assert not raw
        else:assert len(raw)==2*len(j)
        for e,g in enumerate(j):
            k=g["offer"]["packet"];card(k,"train")
            assert k["source"] not in used and [t["id"] for t in g["facts"]]==k["ids"];used.add(k["source"])
            for a in g["offer"]["new_questions"]:
                f,b=[past[v] for v in a["witness"]];i=a["column"]
                assert f["y"]==0 and b["y"]==2 and a["midpoint"]==f["atoms"][i]+b["atoms"][i]
                assert f["atoms"][i]!=b["atoms"][i]
            if other is not None:assert other[e]["facts"]==g["facts"] and other[e]["offer"]["packet"]==k
            else:assert g["facts"]==[receipts[v] for v in k["ids"]]
            a,b=g["facts"];past[a["id"]]=a;past[b["id"]]=b
            s0.update(old_identical=int(k["same_ten"]),informative=int(a["y"]!=b["y"]),
                      harm_help=int({a["y"],b["y"]}=={0,2}),
                      same_ten_harm_help=int(k["same_ten"] and {a["y"],b["y"]}=={0,2}))
            if example is None and m=="relative_active" and k!=methods["joint_active"]["journal"][e]["offer"]["packet"] and {a["y"],b["y"]}=={0,2}:
                example=dict(seed=z["seed"],turn=e,chosen=g,alternative=methods["joint_active"]["journal"][e],
                    paired_steps=[len(useful["train"][f["id"]][1]) for f in g["facts"]])
        new,books[m],models[m]=run(z["prior"],z["warm"],z["menu"],z["cards"],roots,receipts.__getitem__,m,other)
        assert identical(new,methods[m])
    def policy(m):
        who=m.removesuffix("_kept")
        return methods[who]["proposal"] if who in ARMS and (m==who or z["kept"][who]) else None
    d=defaultdict(list)
    for stage in ("validation","held"):
        for k,seq in z[stage].items():
            assert k=="ordinary" or len({e["parent"] for e in seq})==len(seq)
            for e in seq:
                at=e.get("at",0);earlier=e.get("earlier",False);a=e["results"]["A"]
                if k=="focal":
                    name="validation_capture" if stage=="validation" else "held_capture"
                    point,path=useful[name][e["ticket"]];assert at==len(path) and earlier==any(t[3] for t in path)
                for m,r in e["results"].items():
                    p=r["trace"];V.physical(p,128-at);h=policy(m)
                    assert r["req"]==[not p[-1][-2],earlier or any(g[3] for g in p)] and r["steps"]==len(p)
                    assert r["initial"]==a["initial"] and r["actor"]==z["actor_id"][m]
                    x=[z["source"],z["scope"],z["macro"]]
                    digest=hashlib.sha256(json.dumps(x+[h["branch"],h["aliases"]],separators=(",",":")).encode()).hexdigest() if h else z["source"]
                    assert digest==r["actor"]
                    slots={}
                    for l in r["edits"]:
                        assert l["program"]==z["macro"] and l["scope"]==z["scope"]
                        assert V.applies(h,l["atoms"]) and V.values(l["public"])==l["atoms"][10:]
                        slots.update({l["t"]+i:v for i,v in enumerate(l["program"]) if l["t"]+i<len(p)})
                    assert slots=={i:j for i,j,k in r["slots"]}
                    assert all(p[i][0]==(k%8+j%8)%8+8*(j//8) for i,j,k in r["slots"])
                    n.update({stage+"_"+k+"_runs":1,stage+"_"+k+"_steps":len(p)})
                    if m=="A":continue
                    diff=benefit(a,r)
                    if stage=="validation":d[m]+=diff
                    else:
                        who=m.removesuffix("_kept");k0=k+("_kept" if m!=who else "_proposed")
                        groups[who].update({k0+"_runs":1,k0+"_uses":int(bool(slots)),k0+"_fix":int(V.kind(diff)==2),k0+"_harm":int(V.kind(diff)==0)})
    for m in ARMS:assert z["kept"][m]==(policy(m) is not None and 1 in d[m] and -1 not in d[m])
    e0=None
    assert len({q["actual"]["packet"]["source"] for q in z["challenge"]})==len(z["challenge"])
    for q in z["challenge"]:
        r=q["actual"];n.update(challenge_packets=1,challenge_steps=event(r,"held_capture"))
        f,g=r["facts"];x,y=f["y"],g["y"]
        for m in ARMS:
            a=forecast(books[m],models[m],[f["atoms"],g["atoms"]])
            for k,p in a.items():assert abs(p-q["prediction"][m][k])<1e-9
            assert [V.applies(policy(m),t["atoms"]) for t in (f,g)]==q["proposals"][m]
            s=groups[m];s.update(challenge=1)
            if x==y:continue
            p=a["joint_direction"] if m=="joint_active" else a["relative_direction"]
            s.update(held_informative=1,held_called=int(abs(p-.5)>1e-12),
                held_correct=int((p-.5)*(y-x)>1e-12),conditional_log_loss=-log(p if y>x else 1-p))
            if m=="relative_active" and {x,y}=={0,2} and abs(p-.5)>1e-12 and e0 is None:
                e0=dict(seed=z["seed"],packet=r["packet"],facts=r["facts"],forecast=q["prediction"],
                        proposed=q["proposals"],correct=(p-.5)*(y-x)>0)
    return n,example,e0

def main():
    root=HERE/"run2";native=load(root/"native.json");pins=load(root/"start.json")["inputs"]
    assert native["exit"]==native["optimizer_steps"]==0 and native["inputs"]==len(pins)
    for p,h in pins.items():verify_sha(p,h)
    groups={k:Counter() for k in ARMS};sum_=Counter();choices=[];proof=[]
    for i in range(C["n"]):
        seed=C["seed_start"]+i;z=read(root/"data"/f"{seed}.json.gz");assert z["seed"]==seed
        a,b,c=examine(z,groups);sum_.update(a)
        if b:choices.append(b)
        if c:proof.append(c)
    assert sum_==native["counts"] and sum(v for k,v in sum_.items() if k.endswith("_steps"))==native["steps"]
    out=HERE/"analysis1";out.mkdir()
    for k,d in (("summary",dict(native=native,arms=groups)),("instances",dict(chosen=choices,held=proof))):
        with (out/(k+".json")).open("x",encoding="utf8") as f:json.dump(d,f,indent=2,allow_nan=False)
    print(json.dumps(dict(cases=sum_["cases"],steps=native["steps"],arms=groups),indent=2))
if __name__=="__main__":main()
