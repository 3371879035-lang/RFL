"""Independent readback of public input, received evidence, and played outcomes."""
from collections import Counter,defaultdict
from itertools import combinations
from math import lgamma,log
from pathlib import Path
import gzip,hashlib,json
from observe import C,ARMS,NAMES,V263

HERE=Path(__file__).resolve().parent
DIR=((1,0),(1,-1),(0,-1),(-1,-1),(-1,0),(-1,1),(0,1),(1,1))
H=C["horizon"]

def saved(p):
    with gzip.open(p,"rt",encoding="utf8") as f:return json.load(f)
def kind(a):
    return 0 if -1 in a else 2 if 1 in a else 1
def difference(a,b):
    return [int(v)-int(u) for u,v in zip(a,b)]
def physical(path,n):
    assert 0<len(path)<=n and not any(e[-1] or e[-2] for e in path[:-1])
    assert len(path)==n or path[-1][-1] or path[-1][-2]

def values(p):
    a=bytes.fromhex(p["image"]);layers=[[] for _ in range(5)]
    assert len(a)==276
    for i in range(2205):
        if (a[i//8]>>(7-i%8))&1:
            j,k=divmod(i,441);z,x=divmod(k,21);layers[j].append((x-10,z-10))
    out=[]
    for u in p["go"]:
        dx,dz=DIR[u%8]
        for points in layers:
            cell=[0]*12
            for x,z in points:
                r=max(abs(x),abs(z));ring=0 if r<=3 else 1 if r<=7 else 2
                f=x*dx+z*dz;c=z*dx-x*dz
                side=(0 if f>=0 else 2) if abs(f)>=abs(c) else (1 if c>=0 else 3)
                cell[ring*4+side]+=1
            out.extend(cell)
    return out+p["scalar"]+p["trail"]+[p["last"]]

def test(x,j,k,m):
    return int(2*(x[j]-(x[k] if k>=0 else 0))<=m)
def relation(c,x):
    if c[0]==0:return test(x,*c[1:])
    _,r,a,b=c
    return (r>>(relation(a,x)+2*relation(b,x)))&1
def applies(p,x):
    return bool(p and all((relation(c,x)^f)==p["branch"] for c,f in p["aliases"]))
def has_sensor(c):
    return c[1]>=10 if not c[0] else has_sensor(c[2]) or has_sensor(c[3])
def ml(lst):
    n=Counter(lst)
    return lgamma(3)+sum(lgamma(n[x]+1) for x in range(3))-lgamma(len(lst)+3)

def study(z,scores):
    n=Counter(cases=1,eligible=int(z["eligible"]))
    if not z["eligible"]:return n,[],[]
    old=saved(V263/"chase_run1/data"/f'{z["archive"]}.json.gz')
    assert all(z[x]==old[x] for x in ("source","rep","scope","macro"))
    maps={}
    for key in ("train","validation_capture","held_capture"):
        c=z[key];starts={str(e["id"]):e for e in c["prefix"] if e["obs"] is not None}
        good={}
        for r in c["exposures"]:
            p=starts[r["parent"]];old_t=p["trace"];step=r["step"]
            if step is not None:
                assert r["id"]==f'{r["parent"]}/{step[0]}' and 0<=step[0]<8
                trace=old_t+[step]
            else:
                assert r["id"].endswith("/base");trace=old_t
            assert len(trace)==r["at"]
            if "atoms" in r:
                o=r["atoms"];s=r["public"]
                assert o[10:]==values(s)
                if step is None:assert o[:10]==p["obs"]["atoms"] and s["go"]==p["obs"]["go"]
                else:assert not step[-1] and not step[-2] and s["last"]==step[0]
                good[r["id"]]=(r,trace)
        assert c["root"]=={k:q[0]["parent"] for k,q in good.items()}
        n.update({key+"_prefix_steps":sum(len(x["trace"]) for x in c["prefix"]),
                  key+"_prelude_steps":sum(x["step"] is not None for x in c["exposures"]),
                  key+"_inventory":len(good)})
        maps[key]=good
    assert z["menu"]==[dict(id=k,atoms=r["atoms"]) for k,(r,_) in maps["train"].items()]
    def pair(q,name):
        r,poly=maps[name][q["id"]];t=q["trace"];clock=r["at"]
        assert q["atoms"]==r["atoms"] and t["id"]==q["id"] and t["ctx"]==z["scope"]
        assert t["at"]==clock and t["script"]==z["macro"] and t["already"]==any(e[3] for e in poly)
        answers=[]
        for k in ("A","Q"):
            p=t[k];physical(p,H-clock);answers.append([not p[-1][-2],t["already"] or any(e[3] for e in p)])
        d=difference(*answers)
        assert q["delta"]==d and q["y"]==kind(d) and q["physical"]==len(t["A"])+len(t["Q"])
        return q["physical"]
    def fact(raw):
        return {k:raw[k] for k in ("id","atoms","delta","y")}
    assert z["warm"]==[fact(r) for r in z["warm_raw"]]
    n.update(warm_pairs=len(z["warm_raw"]),warm_steps=sum(pair(r,"train") for r in z["warm_raw"]))
    methods=z["methods"];example=[];contrast=[]
    for m in ARMS:
        t=methods[m];c=scores[m];p=t["proposal"];keep=z["kept"][m];past={v["id"]:v for v in z["warm"]}
        fl=t["journal"];r=z["practice_raw"][m]
        if m.endswith("_yoked"):
            assert not r and [q["fact"] for q in fl]==[q["fact"] for q in methods["wide_active"]["journal"]]
        else:assert [q["fact"] for q in fl]==[fact(q) for q in r]
        n.update({m+"_pairs":len(r),m+"_steps":sum(pair(q,"train") for q in r)})
        assert len(fl)==min(C["new_pairs"],len(z["menu"])-len(z["warm"]))
        c.update(cases=1,received=len(fl),proposed=int(bool(p)),retained=int(keep),new_trials=int(
             [q["ticket"] for q in fl]!=[q["ticket"] for q in methods["wide_active"]["journal"]]))
        seen=set()
        for i,q in enumerate(fl):
            v=q["fact"];assert v["id"] not in past and q["ticket"]==v["id"]
            if q["questions"]:assert i in C["open_at"] and m!="coarse_yoked"
            for u in q["questions"]:
                j=u["column"];a,b=[past[k] for k in u["witness"]]
                mid=u["midpoint"]
                assert j not in seen and j>=10 and u["question"]==NAMES[j-10]
                assert a["y"]==0 and b["y"]==2 and a["atoms"][j]!=b["atoms"][j]
                assert mid==a["atoms"][j]+b["atoms"][j]
                focus=m.startswith("question")
                if focus:assert a["atoms"][:10]==b["atoms"][:10]
                groups=defaultdict(list)
                for e in past.values():groups[tuple(e["atoms"][:10]) if focus else ()].append(e)
                gain=0.
                for g in groups.values():
                    gain+=sum(ml([t["y"] for t in g if test(t["atoms"],j,-1,mid)==k]) for k in (0,1))-ml([t["y"] for t in g])
                assert abs(gain-u["conditional_gain"])<1e-9 and gain>0
                seen.add(j)
                if z["train"]["root"][a["id"]]==z["train"]["root"][b["id"]]:c["same_ancestor_questions"]+=1
            past[v["id"]]=v
        assert sorted(seen)==t["opened"] and len(seen)<=C["open_max"]
        by=defaultdict(set);full=defaultdict(set)
        for q in past.values():by[tuple(q["atoms"][:10])].add(q["y"]);full[tuple(q["atoms"])].add(q["y"])
        any_raw=bool(p and any(has_sensor(c) for c,_ in p["aliases"]))
        assert any_raw==t["uses_new_sensor"]
        c.update(opened=int(bool(seen)),questions=len(seen),uses_sensor=int(any_raw),
                 kept_sensor=int(keep and any_raw),old_collision=int(any({0,2}<=v for v in by.values())),
                 new_collision=int(any({0,2}<=v for v in full.values())))
    def hypothesis(m):
        key=m.removesuffix("_kept")
        return methods[key]["proposal"] if key in ARMS and (m==key or z["kept"][key]) else None
    for m,k in z["ids"].items():
        p=hypothesis(m);x=[z["source"],z["scope"],z["macro"]]
        expected=(hashlib.sha256(json.dumps(x+[p["branch"],p["aliases"]],
                   separators=(",",":")).encode()).hexdigest() if p else z["source"])
        assert k==expected
    val=defaultdict(list)
    for phase in ("validation","held"):
        for style,items in z[phase].items():
            for item in items:
                base=item["results"]["A"];st=item.get("at",0);earlier=item.get("prior_pick",False)
                if style=="focal":
                    cap="held_capture" if phase=="held" else "validation_capture";q,tr=maps[cap][item["ticket"]]
                    assert q["at"]==st and earlier==any(l[3] for l in tr)
                for m,r in item["results"].items():
                    p=r["trace"];physical(p,H-st);assert r["steps"]==len(p) and r["initial"]==base["initial"]
                    assert r["req"]==[not p[-1][-2],earlier or any(v[3] for v in p)]
                    assert r["actor"]==z["ids"][m]
                    slots={}
                    for e in r["edits"]:
                        t=e["t"];x=e["atoms"]
                        assert x[10:]==values(e["public"]) and e["base_atoms"]==x[:10]
                        assert e["program"]==z["macro"] and e["scope"]==z["scope"] and applies(hypothesis(m),x)
                        slots.update({t+j:v for j,v in enumerate(e["program"]) if t+j<len(p)})
                    assert slots=={t:j for t,j,k in r["slots"]}
                    assert all(p[t][0]==(b%8+j%8)%8+8*(j//8) for t,j,b in r["slots"])
                    n.update({phase+"_"+style+"_runs":1,phase+"_"+style+"_steps":len(p)})
                    if m=="A":continue
                    d=difference(base["req"],r["req"])
                    if phase=="validation":
                        val[m]+=d
                    else:
                        a=m.removesuffix("_kept");g=style+("_kept" if a!=m else "_proposed")
                        c=scores[a];c.update({g+"_runs":1,g+"_uses":int(bool(r["edits"])),g+"_fix":int(kind(d)==2),g+"_harm":int(kind(d)==0)})
                    if (r["edits"] and m.removesuffix("_kept").startswith("question") and
                        methods[m.removesuffix("_kept")]["uses_new_sensor"] and z["kept"][m.removesuffix("_kept")] and
                        ((phase=="held" and m.endswith("_kept")) or phase=="validation")):
                        a=m.removesuffix("_kept");p0=methods[a]["proposal"]
                        used={q["fact"]["id"]:q["fact"] for q in methods[a]["journal"]}
                        used.update({q["id"]:q for q in z["warm"]})
                        qq=[q for z0 in methods[a]["journal"] for q in z0["questions"]]
                        example.append(dict(seed=z["seed"],phase=phase,style=style,role=m,ticket=item["ticket"],delta=d,
                            edits=r["edits"],retained_program=p0,questions=qq,
                            witness_facts={k:used[k] for q in qq for k in q["witness"]}))
    for m in ARMS:assert z["kept"][m]==(methods[m]["proposal"] is not None and 1 in val[m] and -1 not in val[m])
    pairs=z["marginal"]
    assert [r["actual"]["id"] for r in pairs]==[r["ticket"] for r in z["held"]["focal"]]
    n.update(held_pairs=len(pairs),held_pairs_steps=sum(pair(q["actual"],"held_capture") for q in pairs))
    for q in pairs:
        for m in ARMS:
            r=q["actual"];c=scores[m]
            assert applies(hypothesis(m),r["atoms"])==q["selected"][m]
            assert abs(sum(q["prediction"][m])-1.)<1e-9
            c["log_loss"]-=log(q["prediction"][m][r["y"]])
    for a,b in combinations(pairs,2):
        ra,rb=a["actual"],b["actual"]
        if ra["atoms"][:10]!=rb["atoms"][:10] or {ra["y"],rb["y"]}!={0,2}:continue
        good,bad=(a,b) if ra["y"]==2 else (b,a)
        detail={}
        for m in ARMS:
            q=[x["prediction"][m][2]-x["prediction"][m][0] for x in (good,bad)]
            scores[m].update(held_old_clashes=1,rank_fix=int(q[0]>q[1]+1e-12),
                rank_tie=int(abs(q[0]-q[1])<=1e-12),scope_fix_only=int(good["selected"][m] and not bad["selected"][m]))
            detail[m]=q
        contrast.append(dict(seed=z["seed"],safe=good["actual"]["id"],harm=bad["actual"]["id"],prediction=detail))
    return n,example,contrast

def main():
    p=HERE/"run1";n=json.loads((p/"native.json").read_bytes());s=json.loads((p/"start.json").read_bytes())["inputs"]
    assert n["exit"]==n["optimizer_steps"]==0 and len(s)==n["inputs"]
    for f,h in s.items():
        with Path(f).open("rb") as doc:assert hashlib.file_digest(doc,"sha256").hexdigest()==h
    totals=Counter();scores={m:Counter() for m in ARMS};examples=[];contrasts=[]
    for i in range(C["n"]):
        seed=C["seed_start"]+i;q=saved(p/"data"/f"{seed}.json.gz");assert q["seed"]==seed
        a,b,c=study(q,scores);totals.update(a);examples.extend(b);contrasts.extend(c)
    assert dict(totals)==n["counts"] and sum(v for k,v in totals.items() if k.endswith("_steps"))==n["steps"]
    out=HERE/"analysis1";out.mkdir()
    for f,z in (("summary",dict(native=n,by_arm=scores)),
                ("examples",dict(confirmed_questions=examples,independent_contrasts=contrasts))):
        with (out/(f+".json")).open("x",encoding="utf8") as h:json.dump(z,h,indent=2,allow_nan=False)
    print(json.dumps(dict(actual=n["counts"],cases=len(examples),independent_old_clashes=len(contrasts)),indent=2))
if __name__=="__main__":main()
