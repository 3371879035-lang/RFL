"""Stored physical and policy-transition readback; no new puzzle or pulse executed."""
from collections import Counter
from hashlib import sha256
from importlib.util import spec_from_file_location,module_from_spec
from pathlib import Path
import gzip,json
from revision import C,ARMS,V264,V265,Policy,plan,strategy,category,dlt,infer,offered,learn_receipts

HERE=Path(__file__).resolve().parent
S=spec_from_file_location("read_v264_for_revision",V264/"audit.py")
R=module_from_spec(S);S.loader.exec_module(R)
H=C["horizon"];A=ARMS[:2]

def read(p):
    with gzip.open(p,"rt",encoding="utf8") as f:return json.load(f)
def obj(p):return json.loads(p.read_bytes())
def same(a,b):return json.loads(json.dumps(a,allow_nan=False))==b

def lineage(z,s):
    n=Counter(lives=1);old=read(V265/"run2/data"/f'{z["source"]}.json.gz')
    chosen=next(k for k in C["source_order"] if old["kept"][k])
    assert chosen==z["selected"] and z["initial_expr"]==old["methods"][chosen]["proposal"]
    src=old["actor_id"][chosen+"_kept"];p=Policy(src,z["macro"]);assert same(p.state(),z["initial"])
    pol={m:p for m in ARMS};original=p;hist={m:[] for m in A}
    totals=Counter();wire=z["wiring"];assert wire is not None;found=False
    n.update(native_comparisons=1,native_comparison_steps=wire["actual"]["steps"])
    checkpoints=[];seen={m:set() for m in A};switched={m:[] for m in A};next_use={m:[] for m in A}
    memory_example=None;repeat_example=None
    def outcomes(records,effects,where):
        d={x["id"]:x for r in ("ordinary","searches") for x in records[r]}
        assert len(d)==len(records["ordinary"])+len(records["searches"])
        assert [x["task"] for x in effects]==[r["id"] for r in records["ordinary"]]+[r["id"] for r in records["searches"] if r["point"]]
        for r in d.values():
            assert r["at"]==len(r["prefix"])
            prefix=r["prefix"];extra=r["alternatives"]
            assert r["steps"]==len(prefix)+len(extra)-int(r["point"] is not None and bool(extra))
            if r["point"]:
                assert not r["complete"]
                x=r["point"];assert R.values(x["public"])==x["atoms"][10:] and x["atoms"][130]==r["at"]
                assert R.applies(z["initial_expr"],x["atoms"])
                if extra:assert extra[-1]==prefix[-1]
            if r["complete"]:R.physical(prefix,H)
        n.update({where+"_prefix_steps":sum(r["steps"] for r in d.values()),where+"_tasks":len(effects),
                   where+"_suffix_steps":sum(r["steps"] for x in effects for r in x["results"].values()),
                   where+"_role_runs":sum(len(x["results"]) for x in effects)})
        return d
    def actual(raw,result,ch,who):
        assert result["actor"]==who
        first=raw["point"]
        if not first:
            assert raw["complete"] and ch is None and result["chosen"] is None and not result["suffix"]
        else:assert plan(result["chosen"])==ch
        b=raw["prefix"]+result["suffix"];R.physical(b,H)
        assert result["steps"]==len(result["suffix"])
        assert result["req"]==[not b[-1][-2],any(v[3] for v in b)]
        expected={}
        for t in result["triggers"]:
            assert ch and result["suffix"]
            if t["explicit"]:assert t["t"]==0 and tuple(t["word"])==ch[0]
            else:assert ch[1] and t["t"]>=20 and t["word"]==z["macro"]
            expected.update({t["t"]+j:a for j,a in enumerate(t["word"]) if t["t"]+j<len(result["suffix"])})
        assert (bool(result["triggers"]) and result["triggers"][0]["explicit"])==bool(ch and ch[0])
        assert expected=={i:a for i,a,q in result["slots"]}
        for i,a,q in result["slots"]:assert result["suffix"][i][0]==(q%8+a%8)%8+8*(a//8)
    for t,x in enumerate(z["life"]):
        assert x["cycle"]==t and len(z["life"])==C["cycles"]
        assert same({k:p.state() for k,p in pol.items()},x["before"])
        d=outcomes(x["capture"],x["played"],"deployment");n["cycles"]+=1;played={}
        for r in x["played"]:
            inc=d[r["task"]];has=inc["point"];played[r["task"]]=r["results"];base=r["results"]["kept_frozen"]
            if wire["task"]==r["task"]:
                assert base["suffix"]==wire["actual"]["trace"] and base["req"]==wire["actual"]["req"]
                assert base["actor"]==wire["actual"]["actor"]==src
                found=True
            for m,rr in r["results"].items():
                now=pol[m];plan_=now.at(has["atoms"]) if has else None
                actual(inc,rr,plan_,now.id)
                k=s[m];df=dlt(base["req"],rr["req"])
                k.update(deployed=1,activated=int(bool(has)),deployed_success=int(all(rr["req"])),
                         deployed_fix=int(category(df)==2),deployed_harm=int(category(df)==0))
                if has and plan_!=original.origin:
                    k.update(revised_actually_used=1,revised_trajectory_diff=int(rr["suffix"]!=base["suffix"]))
                    if m in A:seen[m].add(now.id);switched[m].append(t)
        for m in A:
            data=x["practice"][m];limit=C["deployment"]["diagnoses_per_arm"]
            eligible=[q["task"] for q in x["played"] if d[q["task"]]["point"] and not all(q["results"][m]["req"])]
            assert [g["id"] for g in data]==eligible[:limit]
            n.update({m+"_diagnoses":len(data),m+"_practice_runs":3*len(data),
                      m+"_practice_steps":sum(v["run"]["steps"] for a in data for v in a["grid"][1:])})
            learnt=[];k=s[m]
            for y in data:
                raw=d[y["id"]];rr=played[y["id"]][m];go=raw["point"]["public"]["go"];atoms=raw["point"]["atoms"]
                assert y["policy"]==pol[m].id and y["atoms"]==atoms and y["go"]==go
                assert y["grid"][0]["run"]==rr and not all(rr["req"])
                start=plan(rr["chosen"]);nextw=offered(atoms,go,start,original.origin,hist[m]+learnt)
                ls=[start,strategy(start[0],not start[1]),strategy(nextw,start[1]),strategy(nextw,not start[1])]
                assert original.origin in ls and len(set(ls))==4
                for i,(w,q) in enumerate(zip(ls,y["grid"],strict=True)):
                    assert q["cell"]==i and plan(q["strategy"])==w
                    actual(raw,q["run"],w,pol[m].id if i==0 else pol[m].id+f"/actual-test{i}")
                g=y["grid"]
                assert g[0]["run"]["suffix"][:20]==g[1]["run"]["suffix"][:20]
                assert g[2]["run"]["suffix"][:20]==g[3]["run"]["suffix"][:20]
                signs=[dlt(rr["req"],q["run"]["req"]) for q in g];assert signs==y["signs"]
                c=[category(v) for v in signs]
                a,b=learn_receipts(y,"current",original.origin,t),learn_receipts(y,"initial_reference",original.origin,t)
                k.update(diagnoses=1,first_only_fix=int(c[2]==2),later_only_fix=int(c[1]==2),both_fix=int(c[3]==2),
                    both_required=int(c[3]==2 and c[2]!=2 and c[1]!=2),after_revision=int(start!=original.origin),
                    reference_disagrees=sum(i["y"]!=j["y"] for i,j in zip(a,b,strict=True)),
                    reference_repairs_lost=sum(i["y"]==2 and j["y"]!=2 for i,j in zip(a,b,strict=True)))
                if start!=original.origin and any(i["y"]!=j["y"] for i,j in zip(a,b)) and memory_example is None:
                    memory_example=dict(seed=z["seed"],arm=m,cycle=t,incident=y,current=a,initial=b)
                if c[1]==2 and c[2]!=2 and repeat_example is None:
                    repeat_example=dict(seed=z["seed"],arm=m,cycle=t,incident=y)
                learnt+=(a if m=="current" else b)
            assert same(learnt,x["learned"][m])
            hist[m]+=learnt
            h=infer(hist[m],t);assert same(h,x["hypothesis"][m])
            k["proposed"]+=h is not None
            if x["kept"][m]:k["kept"]+=1;next_use[m].append(t)
        val=x["validation"]
        if val is None:
            assert not any(x["hypothesis"].values()) and not any(x["kept"].values())
        else:
            before={m:pol[m].rewrite(h) for m,h in x["hypothesis"].items() if h is not None}
            ud=outcomes(val["capture"],val["played"],"validation")
            assert same({k:q.state() for k,q in before.items()},val["proposed"])
            assert not (set(d)&set(ud));stats={m:[] for m in A}
            for row in val["played"]:
                raw=ud[row["task"]]
                for m,p in before.items():
                    q=pol[m];x0=raw["point"]["atoms"] if raw["point"] else None
                    br,pr=(row["results"][m+tag] for tag in ("/before","/proposal"))
                    actual(raw,br,q.at(x0) if x0 else None,q.id);actual(raw,pr,p.at(x0) if x0 else None,p.id)
                    stats[m]+=dlt(br["req"],pr["req"])
            for m in A:
                keep=1 in stats[m] and -1 not in stats[m];assert keep==x["kept"][m]
                if keep:pol[m]=before[m]
        assert same({m:q.state() for m,q in pol.items()},x["after"])
    assert found and same({m:q.state() for m,q in pol.items()},z["final"])
    for m in A:
        k=s[m]
        k.update(lives=1,lives_with_revision=int(bool(next_use[m])),
                 lives_with_two_kept=int(len(next_use[m])>=2),
                 multiple_deployed_versions=int(len(seen[m])>=2),
                 lives_with_later_actual_use=int(bool(switched[m])))
    held=z["held"];d=outcomes(held["capture"],held["played"],"held");case=None
    for row in held["played"]:
        raw=d[row["task"]];x=raw["point"]["atoms"] if raw["point"] else None;base=row["results"]["kept_frozen"]
        for m,r in row["results"].items():
            p=pol[m];mode=p.at(x) if x else None;actual(raw,r,mode,p.id)
            v=dlt(base["req"],r["req"]);k=s[m];style="focal" if "search" not in raw["source"] and row["task"] not in {a["id"] for a in held["capture"]["ordinary"]} else "ordinary"
            k.update({style+"_runs":1,style+"_fixed":int(category(v)==2),style+"_harm":int(category(v)==0),
                      style+"_success":int(all(r["req"])),style+"_survive":int(r["req"][0]),style+"_picked":int(r["req"][1]),
                      style+"_changed_trace":int(r["suffix"]!=base["suffix"])})
            if m=="current" and category(v)==2 and len(p.rules)>1 and case is None:
                case=dict(seed=z["seed"],kind=style,ticket=row["task"],reference=base,actor=r,patches=p.rules)
    return n,memory_example,repeat_example,case

def main():
    root=HERE/"run1";n=obj(root/"native.json");pin=obj(root/"start.json")
    assert n["inputs"]==len(pin["pins"]) and n["exit"]==n["optimizer_steps"]==0
    for p,h in pin["pins"].items():
        with Path(p).open("rb") as f:assert __import__("hashlib").file_digest(f,"sha256").hexdigest()==h
    s={m:Counter() for m in ARMS};c=Counter();examples=dict(memory=[],repeat=[],held=[])
    found=[]
    for i,m,r in pin["schedule"]:
        seed=C["seed_start"]+10*i+r;z=read(root/"data"/f"{seed}.json.gz")
        assert (z["seed"],z["source"],z["selected"],z["replicate"])==(seed,26561800+i,m,r)
        k,*e=lineage(z,s);c.update(k)
        for name,x in zip(examples,e):
            if x:examples[name].append(x)
        found.append(dict(seed=seed,source=z["source"],roles={
            m:dict(accepted=[q["cycle"] for q in z["life"] if q["kept"][m]],
                   uses=[sum(c["results"][m]["chosen"] is not None and plan(c["results"][m]["chosen"])!=plan(z["initial"]["origin"])
                          for c in a["played"]) for a in z["life"]])
            for m in A}))
    assert c==n["counts"] and sum(v for k,v in c.items() if k.endswith("_steps"))==n["steps"]
    out=HERE/"analysis1";out.mkdir()
    for key,x in (("summary",dict(native=n,estimated=s,lives=found)),("examples",examples)):
        with (out/(key+".json")).open("x",encoding="utf8") as f:json.dump(x,f,indent=2,allow_nan=False)
    print(json.dumps(dict(steps=n["steps"],roles=s),indent=2))
if __name__=="__main__":main()
