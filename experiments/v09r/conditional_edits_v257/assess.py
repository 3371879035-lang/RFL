"""Read completed records only. Reconstruct effects and condition logic without learner/simulator."""
from collections import Counter, defaultdict
from pathlib import Path
from math import isclose
import csv
import gzip
import hashlib
import json

HERE=Path(__file__).resolve().parent
RUN=HERE/"run2"
C=json.loads((HERE/"contract.json").read_bytes())
ARMS=C["paired_learning_arms"]
O=HERE/"analysis1"

def dump(p,z):
    with p.open("x",encoding="utf8") as f:json.dump(z,f,ensure_ascii=False,indent=2,allow_nan=False)

def actual_delta(p,q):
    gained,lost=[],[]
    for i,(a,b) in enumerate(zip(p["requirements"],q["requirements"])):
        if a!=b:
            (gained if b else lost).append(i)
    return gained,lost

def selector(g,x):
    return int((g[0]&x) in g[1])

def is_mixed(ps):
    ds=[actual_delta(v["left"],v["right"]) for v in ps]
    return any(x for x,y in ds) and any(y for x,y in ds)

class Memory:
    def __init__(self,pairs):
        self.events=defaultdict(list)
        for p in pairs:self.add(p)

    def add(self,p):
        a,b=p["sides"]
        if a==b:return
        outcomes=[p["left"],p["right"]]
        g,l=actual_delta(outcomes[a],outcomes[b])
        self.events[p["x"]].append((bool(g and not l),bool(l),p["origin"]))

    def sets(self):
        return ({x for x,v in self.events.items() if any(p for p,q,o in v)},
                {x for x,v in self.events.items() if any(q for p,q,o in v)})

    def support(self,r):
        plus,minus=self.sets()
        src=lambda xs,i:[[x,next(e[2] for e in self.events[x] if e[i])] for x in sorted(xs)]
        assert r==dict(plus=src(plus,0),minus=src(minus,1),contested=sorted(plus&minus))

    def forms(self,arm,n):
        plus,minus=self.sets()
        good=plus-minus
        ss=list(range(1<<n))
        if arm in ("grown","random_grown"):
            ok=[s for s in ss if not {s&x for x in good} & {s&x for x in minus}]
            ss=sorted([s for s in ok if not any(t!=s and t&s==t for t in ok)],key=lambda v:(v.bit_count(),v))
        elif arm=="exact":
            ss=[(1<<n)-1]
        else:
            ss=sorted([s for s in ss if s.bit_count()<=2],
                      key=lambda x:(x.bit_count(),[j for j in range(n) if x>>j&1]))
        forms={}
        for x in ss:
            bad={x&a for a in minus}
            yes={x&a for a in good}-bad
            forms[x]=yes,bad,sum((x&a) in yes for a in good)
        high=max(k[2] for k in forms.values())
        return {s:v for s,v in forms.items() if v[2]==high}

def relay_record(z):
    H=z["external_plant"]
    w=z["warmup"]
    ev=w["events"]
    context=z["contexts"]
    def row(r,prog):
        i,x,s,g,o,cp,ce,z0=r[:8]
        assert (cp,ce)==((-prog[0][x])%5,(-prog[1][x])%5)
        q=(g+sum(c+h[x] for j,(c,h) in enumerate(zip((cp,ce),H[z0])) if s in (0,j+1)))%5
        assert q==o
    for i,r in enumerate(ev):
        assert i==r[0] and r[1] in context[:12]
        row(r,w["programs"][r[-1]])
    by={q["live"]:q for q in w["investigations"]}
    running=0;last_mixed=None;t=8;opens=[]
    for i in w["live"]:
        assert t==i and ev[i][-1]==running
        assert (i in by)==(ev[i][3]!=ev[i][4] and len(opens)<4)
        t+=1
        if i not in by:continue
        d=by[i]
        assert d["before"]==running
        for _ in range(8):
            assert ev[t][2] in (1,2) and ev[t][-1]==running
            t+=1
        def groups(key,program):
            nonlocal t
            result=[]
            for m,(a,b) in enumerate(d[key]):
                assert a==t and b==t+1
                va,vb=ev[a],ev[b]
                assert va[1:4]==vb[1:4] and va[7]==vb[7] and va[2]==m%3 and (va[-1],vb[-1])==(running,program)
                t+=2
                if m%3==0:result.append(([],[]))
                result[-1][0].append(va);result[-1][1].append(vb)
            assert len(result)==3
            return result
        parts=groups("local",d["proposal"])
        vv=groups("whole",d["selected"])
        verdict=[]
        for s in (1,2):
            j=s-1;before,prop=(w["programs"][q][j] for q in (running,d["proposal"]))
            witness=[(l[s],r[s]) for l,r in parts if before[l[s][1]]!=prop[l[s][1]]]
            support=any(a[3]!=a[4] and b[3]==b[4] for a,b in witness)
            bad=any(b[3]!=b[4] for a,b in witness)
            v="unchanged" if before==prop else "contradicted" if bad else "supported" if support else "unwitnessed"
            assert d["parts"][j]==v
            verdict.append(prop if v=="supported" else before)
        assert verdict==w["programs"][d["selected"]]
        pure=lambda l,r:dict(left=dict(requirements=[v[3]==v[4] for v in l]),right=dict(requirements=[v[3]==v[4] for v in r]))
        zz=[pure(l,r) for l,r in vv]
        delta=[actual_delta(p["left"],p["right"]) for p in zz]
        rs=any(g for g,h in delta);hs=any(h for g,h in delta)
        why="unchanged" if running==d["selected"] else "counterexample" if hs else "supported" if rs else "unwitnessed"
        assert d["decision"]==why
        if why=="supported":running=d["selected"]
        opens.append(d)
        if rs and hs:
            last_mixed=d;assert t==len(ev)
            assert [p[z]["raw"] for p in z["opening"] for z in ("left","right")]==[a for l,r in vv for a in (l,r)]
    assert t==len(ev) and len(opens)==len(by) and bool(last_mixed)==z["opened"]
    if not last_mixed:return None,None
    assert z["source"]==[w["programs"][last_mixed[k]] for k in ("before","selected")]
    setting={int(k):v for k,v in z["settings"].items()}
    def check(i,x,side,obj):
        p=obj["raw"]
        assert len(p)==3 and obj["requirements"]==[r[3]==r[4] for r in p]
        # Negative source IDs index the actual records already checked above.
        if i<0:return
        sx,gl,states=setting[i]
        assert sx==x
        for s,r in enumerate(p):
            assert r[1:4]==[x,s,gl[s]] and r[7]==states[s]
            row(r,z["source"][side])
    return {k:v[0] for k,v in setting.items() if k<36},check

def chase_record(z):
    for cname in ("starts","held_starts"):
        for i,s in enumerate(z[cname]):
            assert s["start"]==i
            assert 90101<=s["map"]<=90108 if cname=="starts" else 90109<=s["map"]<=90112
            assert s["at"]==len(s["prefix"])<=(i%4)*4
            assert s["terminal"]==bool(s["prefix"] and any(s["prefix"][-1][-2:]))
            if s["terminal"]:continue
            assert len(s["prefix"])==(i%4)*4
            p=s["public"]
            flags=[p["treasure_visible"],p["nearest_visible"] is not None and p["nearest_visible"]<=6,p["walks"]>=5,
                p["intended_flash_distance"]>=8,p["walk_to_threat"] is not None and p["flash_to_threat"]<p["walk_to_threat"]]
            assert s["x"]==sum((1<<j)*int(v) for j,v in enumerate(flags))
    lookup={s["start"]:s for s in z["starts"] if not s["terminal"]}
    expected=list(lookup)[:8]
    assert [p["case"] for p in z["opening"]]==expected
    assert z["opened"]==(len(lookup)-len(expected)>=18 and is_mixed(z["opening"]))
    assert bool(z["held_starts"])==z["opened"]
    def check(i,x,side,obj,held=False):
        s=z["held_starts"][i] if held else lookup[i]
        a=obj["raw"];t=a["trace"]
        assert i==a["start"] and x==s["x"] and side==a["side"] and a["map"]==s["map"] and a["t"]==s["at"] and a["start_xy"]==s["hero"]
        assert t[0][0]==s["flash" if side else "walk"] and all(0<=r[0]<8 for r in t[1:])
        assert 0<len(t)==a["steps"]<=C["pursuit"]["horizon"] and not any(any(r[-2:]) for r in t[:-1])
        assert a["pickups"]==sum(r[3] for r in t) and t[-1][-2]==a["captured"]
        assert obj["requirements"]==[not t[-1][-2] and (len(t)==C["pursuit"]["horizon"] or t[-1][-1]),a["pickups"]>0]
    return {i:s["x"] for i,s in lookup.items() if i not in expected},check

def case(z,cost):
    domain=z["domain"];f=z.get("family","pursuit");seed=z["seed"];n=4 if domain=="relay" else 5
    opened=z["opened"]
    cost["cases"]+=1;cost["opened"]+=opened
    ctx,check=(relay_record(z) if n==4 else chase_record(z))
    c=Counter()
    type_base=dict(domain=domain,family=f,seed=seed,opened=opened)
    scope_neutral=[]
    def trial(pair,phase):
        for i,k in enumerate(("left","right")):check(pair["case"], pair["x"],pair["sides"][i],pair[k])
        if domain=="pursuit":
            cost[phase+"_rollouts"]+=2;cost[phase+"_steps"]+=sum(pair[d]["raw"]["steps"] for d in ("left","right"))
            for i,k in enumerate(("left","right")):
                key=(pair["case"],pair["sides"][i]);value=pair[k]
                if key not in seen:seen[key]=value
                else:assert seen[key]==value
        elif phase=="paid_scope":cost["paid_scope_jobs"]+=6
    seen={}
    if domain=="relay":cost["warm_jobs"]+=len(z["warmup"]["events"])
    else:
        s=z["starts"]+z["held_starts"];cost["prefix_attempts"]+=len(s)
        cost["prefix_terminal"]+=sum(r["terminal"] for r in s)
        cost["prefix_steps"]+=sum(r["at"] for r in s)
    for p in z["opening"]:trial(p,"warm")
    if not opened:
        assert not z["evaluation"] and not z["arms"]
        return type_base,[],[],None
    for s,r in z["arms"].items():
        mem=Memory(z["opening"]);cur=[0,[]];available=set(ctx)
        changes=[]
        for wave,w in enumerate(r["waves"]):
            assert w["before"]==cur
            for ix,p in enumerate(w["asks"]):
                e=p["pair"];i=e["case"];x=e["x"]
                assert i in available and x==ctx[i] and e["sides"]==[0,1] and e["origin"]==f"probe/{wave}/{ix}"
                forms=mem.forms(s,n);mem.support(p["supports_before"]);assert list(forms)==p["masks"]
                def preds(xx):
                    y=[1 if (xx&k) in a else 0 if (xx&k) in b else -1 for k,(a,b,c) in forms.items()]
                    v=sum(.5 if g<0 else g for g in y)/len(y)
                    return y,round(2*(1.-v)*v,10)
                forecast,score=preds(x);assert forecast==p["forecasts"] and isclose(score,p["disagreement"],abs_tol=1e-10)
                rates={k:preds(ctx[k])[1] for k in available}
                if s!="random_grown" or not max(rates.values()):
                    best=max(rates.values());assert isclose(score,best,abs_tol=1e-10)
                    assert len(mem.events[x])==min(len(mem.events[ctx[k]]) for k,v in rates.items() if v==best)
                else:assert score>0
                available.remove(i);trial(e,"paid_scope");mem.add(e)
            forms=mem.forms(s,n);mem.support(w["supports"])
            assert list(forms)==w["hypothesis_options"]
            mask=w["hypothesis"];keys=sorted(forms[mask][0]);assert mask.bit_count()==min(x.bit_count() for x in forms)
            assert w["proposed"]==([mask,keys] if keys else [0,[]])
            d=[]
            for j,e in enumerate(w["whole"]):
                i=e["case"];x=e["x"]
                assert i in available and x==ctx[i] and e["origin"]==f"whole/{wave}/{j}"
                assert e["sides"]==[selector(cur,x),selector(w["proposed"],x)]
                available.remove(i);trial(e,"paid_scope")
                d.append(actual_delta(e["left"],e["right"]))
            assert w["transitions"]==[list(p) for p in d]
            changed=any(selector(cur,x)!=selector(w["proposed"],x) for x in range(1<<n))
            why="unchanged" if not changed else "counterexample" if any(l for g,l in d) else "keep" if any(g for g,l in d) else "unwitnessed"
            assert w["decision"]==why and w["after"]==(w["proposed"] if why=="keep" else cur)
            assert len(w["whole"])==3 and len(w["asks"])==3
            withdrawn=sum(selector(w["before"],x) and not selector(w["after"],x) for x in range(1<<n))
            added=sum(not selector(w["before"],x) and selector(w["after"],x) for x in range(1<<n))
            changes.append(dict(**type_base,arm=s,wave=wave,mask=mask,mask_bits=mask.bit_count(),decision=why,withdrawn=withdrawn,added=added,changed=changed,
                older_positive=len(w["supports"]["plus"]),older_negative=len(w["supports"]["minus"]),same_context_contradictions=len(w["supports"]["contested"])))
            for e in w["whole"]:mem.add(e)
            cur=w["after"]
        assert cur==r["final"] and len(changes)==3
        mem.support(r["evidence"])
        scope_neutral+=changes
    e_metrics=[];partition=defaultdict(set)
    for e in z["evaluation"]:
        x=e["x"];i=e["case"];fin=e["outcomes"];p,q=fin["P"],fin["Q"]
        assert e["held"]==(domain=="pursuit" or x in z["contexts"][12:])
        all_gates={"P":[0,[]],"Q":[0,[0]],**{a:r["final"] for a,r in z["arms"].items()}}
        gain,loss=actual_delta(p,q)
        if e["held"] and (gain or loss):partition[x].add(-1 if loss else 1)
        for role,v in fin.items():
            side=selector(all_gates[role],x)
            if role in ARMS:
                # Same input and same intervention should produce same factual output,
                # but the evaluator did execute this branch; distinct raw relay IDs are fine.
                expected=q if side else p
                assert expected["requirements"]==v["requirements"]
                if domain=="pursuit":assert expected["raw"]==v["raw"]
            if domain=="pursuit":
                check(i,x,side,v,held=True)
                cost["isolated_rollouts"]+=1;cost["isolated_steps"]+=v["raw"]["steps"]
            else:
                check(i,x,side,v);cost["isolated_jobs"]+=len(v["raw"])
            if not e["held"]:continue
            g,h=actual_delta(p,v)
            direct={x0 for x0,_ in z["arms"].get(role,{}).get("evidence",{}).get("plus",[])}
            row=dict(**type_base,case=i,arm=role,x=x,side=side,helped=bool(g and not h),hurt=bool(h),mixed=bool(g and h),
                gain=len(g),loss=len(h),not_direct_positive_when_applied=bool(side and role in ARMS and x not in direct))
            for j in range(len(p["requirements"])):
                row[f"fix{j}"]=int(j in g);row[f"break{j}"]=int(j in h)
            e_metrics.append(row)
    pc=dict(seed=seed,family=f,positive_and_negative_same_held_xs=sorted(x for x,v in partition.items() if v=={1,-1}))
    return type_base,scope_neutral,e_metrics,pc

def main():
    O.mkdir()
    table=dict(relay=Counter(),pursuit=Counter());sources=[];wrows=[];erows=[];amb=[]
    for p in sorted((RUN/"data").glob("*.gz")):
        with gzip.open(p,"rt",encoding="utf8") as f:values=json.load(f)
        for z in values:
            s,w,e,a=case(z,table[z["domain"]]);sources.append(s);wrows.extend(w);erows.extend(e)
            if a is not None:amb.append(a)
    for name,rr in (("source",sources),("waves",wrows),("held",erows)):
        cols=list(dict.fromkeys(k for q in rr for k in q))
        with (O/(name+".csv")).open("x",encoding="utf8",newline="") as f:
            w=csv.DictWriter(f,cols);w.writeheader();w.writerows(rr)
    by={}
    for f in C["relay"]["families"]+["pursuit"]:
        by[f]=dict(census=sum(s["family"]==f for s in sources),opened=sum(s["family"]==f and s["opened"] for s in sources),arm={})
        for a in ["P","Q",*ARMS]:
            h=[s for s in erows if s["family"]==f and s["arm"]==a]
            w=[s for s in wrows if s["family"]==f and s["arm"]==a]
            by[f]["arm"][a]=dict(held_cases=len(h),held={k:sum(s[k] for s in h) for k in
                ("side","helped","hurt","mixed","gain","loss","not_direct_positive_when_applied","fix0","break0","fix1","break1")},
                queried_proposals=len(w),decisions=Counter(q["decision"] for q in w),
                kept_basis_over2=sum(q["decision"]=="keep" and q["mask_bits"]>2 for q in w),
                kept_shrank_scope=sum(q["withdrawn"]>0 for q in w))
    native=json.loads((RUN/"native.json").read_bytes());assert table==native["counts"]
    inputs=json.loads((RUN/"start.json").read_bytes())["inputs"]
    for n,expected in inputs.items():
        with Path(n).open("rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()==expected
    dump(O/"summary.json",dict(counts=table,families=by,visible_aliases=amb,parameter_updates=0))
    out=dict(actual_sources=len(sources),reconstructed_complete_prospective_trials=len(wrows)*3,
        checked_applicability_probes=len(wrows)*3,isolated_arm_evaluations=len(erows),source_pins=len(inputs))
    dump(O/"check.json",out);print(json.dumps(out))
if __name__=="__main__":main()
