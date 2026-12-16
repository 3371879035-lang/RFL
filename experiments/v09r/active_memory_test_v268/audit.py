"""Read real trial outcomes and rederive the before-action forecasts; no new rollout."""
from collections import Counter,defaultdict
from importlib.util import spec_from_file_location,module_from_spec
from math import exp,log,isclose
from pathlib import Path
import gzip,hashlib,json
from applicability import C,ARMS,V267,Memory,suggest,plan
from revision import V265,Policy,category,dlt,offered,strategy,learn_receipts

HERE=Path(__file__).resolve().parent;V=ARMS[:-1];H=C["horizon"]
S=spec_from_file_location("stored_relation_audit_for_active",V267/"audit.py")
R=module_from_spec(S);S.loader.exec_module(R)
READ=R.R
SCALES=(21,21,21,10,8,8,21,21,8,10)

def load(p):return json.loads(p.read_bytes())
def read(p):
    with gzip.open(p,"rt",encoding="utf8") as f:return json.load(f)
def canon(p):return json.loads(json.dumps(p,allow_nan=False))
def close(a,b):return isclose(a,b,abs_tol=1e-11,rel_tol=1e-10)
def safe(d):return 1 in d and -1 not in d

class Check:
    def __init__(self):
        self.past=[];self.feedback=defaultdict(list)
    def weight(self,u,v,x):
        s=0.
        for a,l in self.feedback[u,v]:
            dist=sum(abs(p-q)/d for p,q,d in zip(x,a,SCALES))/10
            s+=(1+exp(-dist/.35))*l/2
        return 1/(1+exp(-s))
    def prediction(self,u,v,x):
        a,b=[1,1,1],[1,1,1]
        for e in self.past:
            s={plan(r["strategy"]):r["run"]["req"] for r in e["grid"]}
            if u not in s or v not in s:continue
            y=category(dlt(s[u],s[v]))
            if u==plan(e["current"]):a[y]+=1
            b[y]+=1
        m,n=sum(a),sum(b);a=[k/m for k in a];b=[k/n for k in b]
        w=self.weight(u,v,x);p=[x*(1-w)+y*w for x,y in zip(a,b)]
        js=sum((1-w)*x*log(x/z)+w*y*log(y/z) for x,y,z in zip(a,b,p))
        return dict(direct=a,relations=b,mixture=p,w=w,js=max(0.,js),previous_direction=m-3,extra=n-m)
    def offer(self,r,o,start,prior):
        u=plan(o["chosen"]);x=r["point"]["atoms"];alt=offered(x,r["point"]["public"]["go"],u,start,prior)
        menu=(u,strategy(u[0],not u[1]),strategy(alt,u[1]),strategy(alt,not u[1]))
        return menu,[self.prediction(u,t,x) for t in menu[1:]]

def check_life(z,roles,shadow_stats,stages):
    counts=Counter(lives=1);old=read(V265/"run2/data"/f'{z["source"]}.json.gz')
    role=next(m for m in C["source_order"] if old["kept"][m]);assert role==z["role"]
    assert all(z[k]==old[k] for k in ("scope","macro")) and z["expression"]==old["methods"][role]["proposal"]
    origin=Policy(old["actor_id"][role+"_kept"],z["macro"]);assert canon(origin.state())==z["initial"]
    actors={m:origin for m in ARMS}
    check={m:Check() for m in V};memory={m:Memory() for m in V};hist={m:[] for m in V}
    used={m:set() for m in V};steps={m:[] for m in V};examples={};wire=z["wiring"];wire_seen=False
    if wire:counts.update(wiring_runs=1,wiring_steps=wire["actual"]["steps"])
    def panel(cap,played,name,layout):
        raw={x["id"]:x for k in ("ordinary","searches") for x in cap[k]}
        assert len(raw)==sum(len(cap[k]) for k in ("ordinary","searches"))
        a=[x["id"] for x in cap["ordinary"]]+[x["id"] for x in cap["searches"] if x["point"]]
        assert a==[x["task"] for x in played]
        for x in raw.values():
            p=x["prefix"];q=x["alternatives"];point=x["point"]
            assert len(p)==x["at"] and x["steps"]==len(p)+len(q)-int(bool(q and point))
            assert x["map"] in (range(90109,90113) if layout=="new" else range(90101,90109))
            if point:
                assert not x["complete"] and READ.applies(z["expression"],point["atoms"])
                assert point["atoms"][130]==len(p) and READ.values(point["public"])==point["atoms"][10:]
                if q:assert p[-1]==q[-1]
        performed=[a for x in played for a in x["results"].values()]
        counts.update({name+"_tasks":len(played),name+"_runs":len(performed),
            name+"_prefix_steps":sum(x["steps"] for x in raw.values()),
            name+"_suffix_steps":sum(x["steps"] for x in performed)})
        return raw
    def trace(o,p,a,id):
        frame=o["point"];path=o["prefix"]+p["suffix"]
        assert p["actor"]==id and p["steps"]==len(p["suffix"]);READ.physical(path,H)
        assert p["req"]==[not path[-1][-2],any(x[3] for x in path)]
        if a is not None:assert frame and plan(p["chosen"])==a
        else:assert not frame and p["chosen"] is None and not p["suffix"]
        ex={}
        for t in p["triggers"]:
            if t["explicit"]:assert t["t"]==0 and t["word"]==list(a[0])
            else:assert a[1] and t["t"]>=20 and t["word"]==z["macro"]
            ex.update({t["t"]+i:v for i,v in enumerate(t["word"]) if t["t"]+i<len(p["suffix"])})
        assert ex=={i:j for i,j,k in p["slots"]}
        assert all(p["suffix"][i][0]==(k%8+j%8)%8+8*(j//8) for i,j,k in p["slots"])
    def play(raw,rows,ps):
        for e in rows:
            p=raw[e["task"]];x=p["point"]
            assert set(e["results"])==set(ps)
            for m,u in e["results"].items():
                a=ps[m];trace(p,u,a.at(x["atoms"]) if x else None,a.id)
    def scored(s,m,loc,key,output,base):
        d=category(dlt(base["req"],output["req"]))
        for t in (s,stages[loc][m]):
            t.update({key+"_tasks":1,key+"_succeeded":int(all(output["req"])),
               key+"_repair":int(d==2),key+"_harm":int(d==0),
               key+"_change":int(output["suffix"]!=base["suffix"])})
    for t,cycle in enumerate(z["life"]):
        region="original" if t<C["switch_to_new"] else "new" if t<C["return_to_old"] else "return"
        assert t==cycle["cycle"] and region==cycle["stage"]
        assert canon({r:p.state() for r,p in actors.items()})==cycle["before"]
        raw=panel(cycle["capture"],cycle["played"],"deployment",region);counts["cycles"]+=1
        play(raw,cycle["played"],actors);dep={p["task"]:p["results"] for p in cycle["played"]}
        if wire and wire["task"] in dep:
            a=dep[wire["task"]]["kept_frozen"]
            assert a["suffix"]==wire["actual"]["trace"] and a["req"]==wire["actual"]["req"]
            wire_seen=True
        for r in dep.values():
            base=r["kept_frozen"]
            for m,p in r.items():
                scored(roles[m],m,region,"deploy",p,base)
                if m in V and p["suffix"]!=base["suffix"]:used[m].add(actors[m].id)
        rules={}
        for m in V:
            rows=[(raw[k],q[m]) for k,q in dep.items() if raw[k]["point"] and not all(q[m]["req"])]
            c=check[m];led=memory[m];prior=hist[m];now=[];s=roles[m];stage=stages[region][m]
            ins=cycle["practice"][m]
            assert len(ins)==min(len(rows),C["deployment"]["diagnoses_per_arm"])
            counts.update({m+"_packets":len(ins),m+"_practices":3*len(ins),
                  m+"_practice_steps":sum(q["run"]["steps"] for d in ins for q in d["incident"]["grid"][1:])})
            for row in ins:
                g=row["incident"];sel=row["selection"];choice=sel["chosen"]
                available=[r["id"] for r,p in rows];assert available==sel["available"]
                menu=[c.offer(r,p,origin.origin,prior+now) for r,p in rows]
                ranks=[max(q["js"] for q in fx) for w,fx in menu]
                win=max(range(len(rows)),key=lambda a:round(ranks[a],12)) if m=="active" else 0
                r,b=rows.pop(win);shape,proposal=menu[win]
                assert choice["id"]==r["id"]==g["id"] and sel["earliest"]==available[0]
                assert canon(shape)==choice["menu"] and close(choice["information"],ranks[win])
                assert close(sel["earliest_information"],ranks[0])
                assert g["grid"][0]["run"]==b and plan(g["current"])==shape[0] and g["cycle"]==t
                assert g["policy"]==actors[m].id and origin.origin in shape and len(set(shape))==4
                x=r["point"];assert g["atoms"]==x["atoms"] and g["go"]==x["public"]["go"]
                gt=g["grid"]
                for j,(q,k) in enumerate(zip(gt,shape,strict=True)):
                    assert q["cell"]==j and plan(q["strategy"])==k
                    trace(r,q["run"],k,actors[m].id if not j else actors[m].id+f"/actual-test{j}")
                assert gt[0]["run"]["suffix"][:20]==gt[1]["run"]["suffix"][:20]
                assert gt[2]["run"]["suffix"][:20]==gt[3]["run"]["suffix"][:20]
                for z1 in (s,stage):
                    z1.update(probes=1,probe_changed=int(win!=0),disagreement=int(ranks[win]>1e-12))
                revised=[]
                for q,p,f,rr in zip(gt[1:],proposal,choice["expect"],row["feedback"],strict=True):
                    k=plan(q["strategy"]);u=shape[0]
                    assert plan(f["from"])==u and plan(f["to"])==k
                    for key,a in p.items():
                        if isinstance(a,list):assert all(close(x,y) for x,y in zip(a,f[key],strict=True))
                        else:assert close(a,f[key])
                    y=category(dlt(b["req"],q["run"]["req"]))
                    p1,p2=p["direct"][y],p["relations"][y]
                    d=log(p2)-log(p1);assert rr["label"]==y and close(rr["log_ratio"],d)
                    if d!=0:c.feedback[u,k].append((x["atoms"],d))
                    wt=c.weight(u,k,x["atoms"]);assert close(wt,rr["subsequent_weight"])
                    for z0 in (s,stage):
                        z0.update(with_extra=int(f["extra"]>0))
                        if f["extra"]:
                            z0.update(loss_direct=-log(p1),loss_full=-log(p2),loss_live=-log(f["mixture"][y]),
                                      measured_support=int(d>1e-12),measured_opposition=int(d<-1e-12))
                    revised.append((wt,p["w"],d))
                assert canon(led.receive(g,choice["expect"]))==row["feedback"]
                c.past.append(g);now+=learn_receipts(g,"current",origin.origin,t)
                if m=="active" and win and any(abs(p-q)>1e-6 for p,q,d in revised) and "contrast" not in examples:
                    examples["contrast"]=dict(seed=z["seed"],cycle=t,stage=region,row=row)
            prior+=now;assert canon(now)==cycle["fresh"][m]
            p,h=suggest(led,prior,now,t,m);assert canon(p)==cycle["proposal"][m] and canon(h)==cycle["retrieval"][m]
            rules[m]=p
            for z0 in (s,stage):
                z0.update(proposals=int(p is not None),kept=int(cycle["kept"][m]),changed=int(h["changed"]),older=len(h["extra"]))
        ref=cycle["retrieval"]["active"]["uncalibrated"] if cycle["retrieval"]["active"]["changed"] else None
        proposes={m:actors[m].rewrite(p) for m,p in rules.items() if p is not None}
        val=cycle["validation"]
        if val is None:assert not proposes and ref is None and not any(cycle["kept"].values())
        else:
            sh=actors["active"].rewrite(ref) if ref else None
            chosen={}
            for m in V:
                if m in proposes or (m=="active" and sh):chosen[m+"/before"]=actors[m]
                if m in proposes:chosen[m+"/proposal"]=proposes[m]
            if sh:chosen["active/full_shadow"]=sh
            assert canon(sh.state() if sh else None)==val["shadow"] and canon({m:r.state() for m,r in proposes.items()})==val["proposed"]
            rd=panel(val["capture"],val["played"],"adoption",region)
            assert not(set(rd)&set(raw));play(rd,val["played"],chosen)
            for m in V:
                diffs=[q for r in val["played"] for q in dlt(r["results"][m+"/before"]["req"],r["results"][m+"/proposal"]["req"])] if m in proposes else []
                assert safe(diffs)==cycle["kept"][m]
            if sh:
                p="active/proposal" if "active" in proposes else "active/before"
                s0="active/full_shadow";before="active/before"
                a,b=[],[];diff=[]
                for q in val["played"]:
                    m=q["results"];d=dlt(m[s0]["req"],m[p]["req"])
                    a+=dlt(m[before]["req"],m[s0]["req"]);b+=dlt(m[before]["req"],m[p]["req"])
                    shadow_stats.update(tasks=1,repair=int(category(d)==2),harm=int(category(d)==0),
                                        acted_differently=int(m[s0]["suffix"]!=m[p]["suffix"]))
                    if d!=[0,0]:diff.append(dict(task=q["task"],map=rd[q["task"]]["map"],r0=m[before]["req"],
                          shadow=m[s0]["req"],active=m[p]["req"],programs=[m[u]["chosen"] for u in (s0,p)]))
                counts.update(shadow_runs=len(val["played"]),shadow_steps_included=sum(r["results"][s0]["steps"] for r in val["played"]))
                shadow_stats.update(rounds=1,only_active=int(safe(b) and not safe(a)),only_shadow=int(safe(a) and not safe(b)),
                                    active_pass=int(safe(b)),shadow_pass=int(safe(a)))
                if diff and "casting" not in examples:
                    examples["casting"]=dict(seed=z["seed"],cycle=t,stage=region,shadow_pass=safe(a),active_pass=safe(b),
                        proposal=rules["active"],shadow_rule=ref,cases=diff)
        for m,k in cycle["kept"].items():
            if k:steps[m].append(t);actors[m]=proposes[m]
        assert canon({m:q.state() for m,q in actors.items()})==cycle["after"]
    assert (wire is None or wire_seen) and canon({r:p.state() for r,p in actors.items()})==z["final"]
    for m in V:
        roles[m].update(changed_lives=int(bool(steps[m])),repeated_lives=int(len(steps[m])>=2),
                        deployed_multiple=int(len(used[m])>=2))
    for tag,r in z["held"].items():
        raw=panel(r["capture"],r["played"],"held",tag);play(raw,r["played"],actors)
        normals={q["id"] for q in r["capture"]["ordinary"]}
        for e in r["played"]:
            m=e["results"];k="held_"+tag+("_ordinary" if e["task"] in normals else "_focal")
            for j,q in m.items():scored(roles[j],j,tag,k,q,m["kept_frozen"])
    return counts,examples

def main():
    p=HERE/"run1";n=load(p/"native.json");s=load(p/"start.json");h=s["pins"]
    assert n["exit"]==n["optimizer_steps"]==0 and n["inputs"]==len(h)
    for f,v in h.items():
        with Path(f).open("rb") as b:assert hashlib.file_digest(b,"sha256").hexdigest()==v
    stage={r:{m:Counter() for m in ARMS} for r in ("original","new","return")}
    scores={m:Counter() for m in ARMS};shadow=Counter();counts=Counter();examples=[]
    for i,w,j in s["queue"]:
        seed=C["seed_start"]+10*i+j;z=read(p/"data"/f"{seed}.json.gz")
        assert (z["seed"],z["source"],z["role"],z["replicate"])==(seed,C["source_low"]+i,w,j)
        a,b=check_life(z,scores,shadow,stage);counts.update(a)
        if b:examples.append(b)
    assert dict(counts)==n["counts"] and sum(v for k,v in counts.items() if k.endswith("_steps"))==n["steps"]
    out=HERE/"analysis1";out.mkdir()
    for name,item in (("summary",dict(native=n,roles=scores,same_facts=shadow,stages=stage)),("examples",examples)):
        with (out/(name+".json")).open("x",encoding="utf8") as f:json.dump(item,f,indent=2,allow_nan=False)
    print(json.dumps(dict(steps=n["steps"],roles=scores,same_facts=shadow),indent=2))
if __name__=="__main__":main()
