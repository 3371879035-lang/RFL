"""Recompute inquiry and whole-action result from receipts. Does not import the learner or simulators."""
from collections import Counter
from itertools import product,combinations
from pathlib import Path
from math import exp,lgamma,log,isclose
import gzip,hashlib,json
HERE=Path(__file__).resolve().parent
C=json.loads((HERE/"contract.json").read_bytes());H=C["whole"]["horizon"]
METHODS=C["methods"]
PORT=HERE/"port"
PREV=HERE.parent/"feedback_not_finished_v260"

def stored(p):
    with gzip.open(p,"rt",encoding="utf8") as f:return json.load(f)
def pins(d):
    z=json.loads((d/"start.json").read_bytes())["inputs"]
    for p,r in z.items():
        with Path(p).open("rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()==r
    return len(z)
def close(a,b):
    if not isinstance(a,(list,tuple)):assert isclose(a,b,rel_tol=1e-10,abs_tol=1e-12),(a,b)
    else:
        assert len(a)==len(b)
        for x,y in zip(a,b):close(x,y)
def sign(d):
    return 0 if -1 in d else 2 if 1 in d else 1
def value(o,a):
    i,j=a[:2]
    return o[i] if j<0 else o[i]-o[j]
def bit(o,a):
    return int(2*value(o,a)<=a[2])^a[3]
def group(rule,o):return bit(o,rule[0]) if rule else 0

def posterior(rules,history):
    counts=[[[1,1,1],[1,1,1]] for _ in rules]
    for row in history:
        for rule,c in zip(rules,counts):
            c[group(rule,row["atoms"])][row["y"]]+=1
    k=len(rules)-1
    fit=[sum(lgamma(3)-lgamma(sum(n))+sum(lgamma(x) for x in n) for n in c)
         - (log(2*(k if i else 1)) if k else 0) for i,c in enumerate(counts)]
    p=[exp(v-max(fit)) for v in fit]
    return counts,[v/sum(p) for v in p]

def forecast(rules,cs,ws,o):
    out=[0.]*3;unclear=0
    for r,c,w in zip(rules,cs,ws):
        bs=[bit(o,a) for a in r] if r else [0]
        unclear+=len(set(bs))>1
        for b in bs:
            for i in range(3):out[i]+=w*c[b][i]/sum(c[b])/len(bs)
    return out,unclear

def info(rules,cs,ws,settings):
    flat=[tuple(group(r,o) for o in settings) for r in rules]
    score=0.
    for ys in product(range(3),repeat=len(settings)):
        p=[]
        for counts,ks in zip(cs,flat):
            seen=Counter();same=Counter();chance=1.
            for k,y in zip(ks,ys):
                chance*=(counts[k][y]+seen[k,y])/(sum(counts[k])+same[k])
                seen[k,y]+=1;same[k]+=1
            p.append(chance)
        q=sum(w*v for w,v in zip(ws,p))
        score+=sum(w*v*log(v/q) for w,v in zip(ws,p))
    return score

def rules_check(rules,history,left,terms):
    assert rules and rules[0]==[]
    seen={p["id"]:p for p in history}
    obs=[r["atoms"] for r in history+list(left.values())]
    all_terms={(i,j,value(a["atoms"],(i,j))+value(b["atoms"],(i,j)))
               for a in history if a["y"]==0 for b in history if b["y"]==2
               for i,j in terms if value(a["atoms"],(i,j))!=value(b["atoms"],(i,j))}
    prior=set()
    for rule in rules[1:]:
        assert rule
        key=tuple(bit(o,rule[0]) for o in obs)
        assert key[0]==0 and key not in prior;prior.add(key)
        for a in rule:
            lo,hi=map(seen.__getitem__,a[4])
            assert lo["y"]==0 and hi["y"]==2
            l,r=value(lo["atoms"],a),value(hi["atoms"],a)
            assert l!=r and l+r==a[2] and tuple(bit(o,a) for o in obs)==key
            all_terms.remove(tuple(a[:3]))
    assert not all_terms

def dialogue(spec,method,past,tickets,terms,physical,waves=2):
    remaining={r["id"]:r for r in tickets};history=past[:];used=set();all_trials=0;paid=0
    assert len(spec["journal"])==min((len(tickets)+2)//3,waves)
    if not spec["journal"]:raise AssertionError("No actual inquiry on declared support")
    for wave in spec["journal"]:
        rules=wave["rules"];rules_check(rules,history,remaining,terms)
        cs,ws=posterior(rules,history);close(ws,wave["prior"])
        trials,dec=wave["trials"],wave["decisions"]
        n=min(len(remaining),3);assert len(trials)==n
        assert len(dec)==(n if method=="sequential" else 1)
        assert [i for b in dec for i in b["ids"]]==[t["ticket"] for t in trials]
        def verify(d):
            o=[remaining[k]["atoms"] for k in d["ids"]]
            m=info(rules,cs,ws,o) if method!="top_individual" else sum(info(rules,cs,ws,[x]) for x in o)
            close(m,d["predicted_information"])
        if method!="sequential":verify(dec[0])
        for i,t in enumerate(trials):
            if method=="sequential":verify(dec[i])
            q=t["receipt"];j=t["ticket"];o=remaining.pop(j)
            assert j not in used and q["id"]==j and q["atoms"]==o["atoms"]
            p,u=forecast(rules,cs,ws,o["atoms"]);assert u==0;close(p,t["forecast"])
            paid+=physical(q,o);all_trials+=1
            assert sign(q["delta"])==q["y"]
            used.add(j);history.append(q);cs,ws=posterior(rules,history);close(ws,t["after"])
        close(ws,wave["posterior"])
    assert spec["tested"]==sorted(used)
    proposals=[]
    for k,r in enumerate(rules[1:],1):
        for b in range(2):
            ips=[h for h in history if group(r,h["atoms"])==b]
            plus=[h["id"] for h in ips if h["y"]==2 and h["id"] in used]
            minus=[h["id"] for h in history if group(r,h["atoms"])!=b and h["y"]==0]
            if plus and minus and sum(h["y"]==2 for h in ips)>sum(h["y"]==0 for h in ips):
                # Recomputed odds have been checked above; exact float ties follow the archived computation.
                proposals.append(((wave["posterior"][k],len(plus),-k,-b),dict(hypothesis=k,branch=b,aliases=r,repairs=plus,other_harms=minus)))
    assert spec["proposal"]==(max(proposals,key=lambda r:r[0])[1] if proposals else None)
    return all_trials,paid,(rules,cs,ws)

def trace_end(path,t):
    assert 0<len(path)<=H-t and not any(r[-1] or r[-2] for r in path[:-1])
    return t+len(path)==H or path[-1][-1] or path[-1][-2]
def visible_end(t):
    terms=[]
    for key in ("A","Q"):
        q=t[key][:t["age"]]
        cap=bool(q and q[-1][-2])
        end=cap or t["at"]+t["age"]==H or bool(q and q[-1][-1])
        hit=t["already"] or any(r[3]>0 for r in q)
        terms.append((0 if cap else 1 if end else None,1 if hit else 0 if end else None))
    a,b=terms
    return [None if x is None or y is None else y-x for x,y in zip(a,b)]
def key(r,o):
    return [o["x"]]+[int(2*value(o["atoms"],a)<=a[2]) for a in r]
def compare_roles(a,b):
    return [int(y)-int(x) for x,y in zip(a["req"],b["req"])]

def source(seed,digest,rep):
    i=seed-C["seed_start"];contexts={}
    all_paths=[PREV/"run1/data"/f"{26029100+i}.json.gz",PREV/"challenge/run1/data"/f"{26073100+i}.json.gz"]
    for k,p in enumerate(all_paths):
        old=stored(p);assert old.get("baseline",old.get("base"))==digest and old["rep"]==rep
        obs={str(f["id"]):f.get("observed",f.get("obs")) for f in old["prefix"]}
        for j,s in old["shared"].items():
            for n,t in [("shared",s)]+[(m,row["rows"][j]) for m,row in old["methods"].items()]:
                d=visible_end(t)
                if None not in d:
                    atoms=obs[j]["atoms"];ctx=tuple(s["ctx"]);assert list(ctx)==key(rep,obs[j])
                    contexts.setdefault(ctx,[]).append(dict(id=f"old/{k}/{j}",source=n,atoms=atoms,delta=d,y=sign(d)))
                    break
    conflict=[(a,v) for a,v in contexts.items() if {0,2}<={h["y"] for h in v}]
    if not conflict:return [],[],0
    def order(item):
        k,v=item
        return -min(sum(h["y"]==s for h in v) for s in (0,2)),-len(v),k
    k,v=min(conflict,key=order)
    return list(k),v,len(conflict)

def chase(z):
    seed=z["seed"];rep=z["rep"];scope,past,n=source(seed,z["original"],rep)
    assert (scope,past,n)==(z["scope"],z["past"],z["conflicting_scopes"])
    assert z["eligible"]==bool(scope)
    totals=Counter(clusters=1,eligible=bool(scope),actual_old_facts=len(past));mstats={m:Counter() for m in METHODS}
    if not scope:return totals,mstats,None
    def catalogue(rows):
        options={}
        for r in rows:
            obs=r["obs"];t=r["trace"]
            assert not t or trace_end(t,0)==(obs is None)
            if obs is None:
                assert t
                continue
            assert key(rep,obs)==scope
            id=str(r["id"]);assert id not in options
            options[id]=r
        return options
    def invoice(q,ref):
        raw=q["trace"];r=ref["trace"]
        assert q["atoms"]==ref["obs"]["atoms"] and raw["id"]==ref["id"]
        assert raw["ctx"]==scope and raw["script"]==z["word"] and raw["at"]==len(r)
        assert raw["already"]==any(a[3] for a in r)
        assert raw["age"]==max(len(raw[k]) for k in ("A","Q"))
        assert all(trace_end(raw[k],len(r)) for k in ("A","Q"))
        assert visible_end(raw)==q["delta"]
        count=len(raw["A"])+len(raw["Q"]);assert count==q["physical"]
        return count
    pool=catalogue(z["planned_prefixes"]);hpool=catalogue(z["held_probe_prefixes"])
    tickets=[dict(id=i,atoms=r["obs"]["atoms"]) for i,r in pool.items()]
    assert z["public_tickets"]==tickets
    totals.update(train_prefix_steps=sum(len(r["trace"]) for r in z["planned_prefixes"]),
                  prefix_count=len(z["planned_prefixes"]),train_cases=len(tickets),
                  held_prefix_steps=sum(len(r["trace"]) for r in z["held_probe_prefixes"]),
                  held_probe_count=len(hpool))
    terms=[(i,-1) for i in range(10)]+[q for u in [(0,1,2),(4,5,8),(6,7)] for q in combinations(u,2)]
    b={};spec=z["methods"];ids={"A":z["original"]}
    for m in METHODS:
        n,steps,b[m]=dialogue(spec[m],m,past,tickets,terms,lambda q,o:invoice(q,pool[o["id"]]))
        totals.update({m+"_pairs":n,m+"_steps":steps})
        p=spec[m]["proposal"];mstats[m].update(eligible=1,proposed=int(p is not None),retained=z["retained"][m])
        ids[m]=z["original"]
        if p:
            obj=[z["original"],scope,z["word"],[q[:4] for q in p["aliases"]],p["branch"]]
            ids[m]=hashlib.sha256(json.dumps(obj,separators=(",",":")).encode("ascii")).hexdigest()
        ids[m+"_kept"]=ids[m] if z["retained"][m] else ids["A"]
    assert z["actual_ids"]==ids
    for phase in ("validation","held"):
        assert len(z[phase])==(C["whole"]["training_episodes"] if phase=="validation" else C["whole"]["held_episodes"])
        for row in z[phase]:
            assert set(row["result"])==set(C["whole"][phase+"_roles"])
            for who,r in row["result"].items():
                assert r["actor"]==ids[who] and r["initial"]==row["result"]["A"]["initial"]
                t=r["trace"];assert trace_end(t,0) and r["steps"]==len(t)
                cap=t[-1][-2];picked=sum(a[3] for a in t)
                assert (cap,picked)==(r["captured"],r["got"]) and r["req"]==[not cap,picked>0]
                orig=who.removesuffix("_kept")
                p=spec[orig]["proposal"] if orig in METHODS and ids[who]!=ids["A"] else None
                cmd={}
                for e in r["edits"]:
                    assert p is not None and e["plan"]==z["word"]
                    assert e["ctx"]==key(rep+[q[:3] for q in p["aliases"]],e["obs"])
                    assert e["ctx"][:len(scope)]==scope
                    assert all(bit(e["obs"]["atoms"],q)==p["branch"] for q in p["aliases"])
                    cmd.update({e["t"]+i:a for i,a in enumerate(e["plan"]) if e["t"]+i<len(t)})
                assert {i:a for i,a,b0 in r["forced_slots"]}==cmd
                assert all(t[i][0]==(a%8+b0%8)%8+(a//8)*8 for i,a,b0 in r["forced_slots"])
                totals.update({phase+"_rollouts":1,phase+"_steps":len(t)})
                if phase=="held":
                    for m in METHODS:
                        if who==m or who==m+"_kept":
                            mark="kept" if who.endswith("_kept") else "proposed"
                            mstats[m].update({mark+"_survive":int(r["req"][0]),mark+"_pick":int(r["req"][1]),
                                              mark+"_edits":len(r["edits"]),mark+"_episodes":1})
                        if who=="A":mstats[m].update(A_survive=int(r["req"][0]),A_pick=int(r["req"][1]))
    for m in METHODS:
        effects=[d for r in z["validation"] for d in compare_roles(r["result"]["A"],r["result"][m])]
        assert z["retained"][m]==(1 in effects and -1 not in effects)
    assert [r["witness"]["id"] for r in z["held_probes"]]==list(hpool)
    for q in z["held_probes"]:
        r=q["witness"];totals["held_probe_steps"]+=invoice(r,hpool[r["id"]])
        o=r["atoms"];y=r["y"]
        for m in METHODS:
            p0=b[m];v,u=forecast(*p0,o)
            assert u==q["predictions"][m]["ambiguous_groups"];close(v,q["predictions"][m]["p"])
            p=spec[m]["proposal"]
            allow=p is not None and all(bit(o,a)==p["branch"] for a in p["aliases"])
            assert allow==q["allowed"][m]
            mstats[m].update(ambiguous_tickets=int(u>0),paired_test=1,
                log_loss=-log(v[y]),**({("harm","same","repair")[y]:1} if allow else {}))
    first=spec["joint"]["journal"][0];r=first["rules"];cs,ws=posterior(r,past)
    ticket={t["id"]:t["atoms"] for t in tickets}
    plan={m:[i for j in spec[m]["journal"][0]["decisions"] for i in j["ids"]] for m in METHODS}
    selected_information={m:info(r,cs,ws,[ticket[i] for i in v]) for m,v in plan.items()}
    assert selected_information["joint"]+1e-10>=max(selected_information.values())
    return totals,mstats,dict(seed=seed,scope=scope,word=z["word"],past=[Counter(a["y"] for a in past)],plans=plan,
        first_responses={m:[x["receipt"]["delta"] for x in spec[m]["journal"][0]["trials"]] for m in METHODS},
        joint_information_on_selected_sets=selected_information,retained=z["retained"])

def main():
    from port_readback import every_world
    done=json.loads((HERE/"run1/native.json").read_bytes())
    assert done["exit"]==done["optimizer_steps"]==0 and done["files"]==pins(HERE/"run1")
    p=HERE/"run1/data";raw=Counter();by={m:Counter() for m in METHODS};cases=[]
    for i in range(C["n"]):
        seed=C["seed_start"]+i;z=stored(p/f"{seed}.json.gz");assert z["seed"]==seed
        a,b,u=chase(z);raw.update(a)
        for m in METHODS:by[m].update(b[m])
        if u:cases.append(u)
    assert raw==Counter(done["counts"])
    assert sum(v for k,v in raw.items() if k.endswith("_steps"))==done["env_steps"]
    gen,port_example=every_world(PORT)
    order={m:sum(set(c["plans"][m])!=set(c["plans"]["joint"]) for c in cases) for m in METHODS[1:]}
    summary=dict(chase=dict(counts=raw,env_steps=done["env_steps"],methods=by,different_first_plans=order),
        relay=gen,optimizer_steps=0)
    path=HERE/"analysis1";path.mkdir()
    for name,v in (("summary",summary),("examples",dict(chase=cases,relay=port_example))):
        with (path/(name+".json")).open("x",encoding="utf8") as f:json.dump(v,f,indent=2,ensure_ascii=False,allow_nan=False)
    print(json.dumps(summary,indent=2))
if __name__=="__main__":main()
