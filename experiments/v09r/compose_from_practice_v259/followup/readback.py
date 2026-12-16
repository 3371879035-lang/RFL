from collections import defaultdict,Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import csv,hashlib,json,sys
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from assess import openz,sha,key,path,signed
C=json.loads((HERE/"contract.json").read_bytes());O=HERE/"analysis1";D=HERE/"run1"
H=C["horizon"]

def uid(base,rows):
    return hashlib.sha256(json.dumps([base,list(rows.items())],separators=(",",":")).encode("ascii")).hexdigest() if rows else base

def track(p,rep,stamp,rows,n=H):
    path(p,n);assert p["actor"]==stamp
    cs=[];prev=-20
    for e in p["edits"]:
        t=e["t"];k=key(e["obs"],rep);assert tuple(e["ctx"])==k and tuple(e["plan"])==rows[k] and t>=prev+20
        cs.extend((t+j,s) for j,s in enumerate(rows[k]) if t+j<p["steps"]);prev=t
    assert cs==[(a,b) for a,b,c in p["forced_slots"]]

def local(a,t):
    if H-t<20:return None
    trace=a["trace"][t:t+20]
    assert trace
    return [not trace[-1][-2] and (len(trace)==20 or trace[-1][-1]),any(e[3] for e in trace)]

def verify(pathname):
    z=openz(pathname);parent=ROOT/"run1"/"data"/z["source"]
    assert sha(parent)==z["source_sha"]
    p=openz(parent);base=p["base"];rep=p["rep"]
    assert base==z["base"] and p["policies"]["compose"]==z["entries"]
    rows={tuple(a["ctx"]):tuple(a["program"]) for a in z["entries"]}
    sig=uid(base,rows);assert sig==z["original"]==p["actors"]["compose"]
    once=hashlib.sha256((sig+"/only-first").encode("ascii")).hexdigest() if rows else base
    c=Counter(seeds=1);summary=Counter();info=[];traj=[];failures=Counter();effects=defaultdict(list)
    def track_cost(pay,out):
        c["trajectory_"+pay]+=1;c["steps_"+pay]+=out["steps"]
    for e in z["feedback"]:
        assert 90101<=e["map"]<=90108
        a,b,f=(e[r] for r in ("ordinary","repeated","first_only"))
        for name,t0,h,m in (("ordinary",a,base,{}),("repeated",b,sig,rows),("first_only",f,once,rows)):
            track(t0,rep,h,m);track_cost(name,t0)
        assert len(set(tuple(p["initial"]) for p in (a,b,f)))==1
        assert f["edits"]==b["edits"][:1]
        if b["edits"]:
            t=b["edits"][0]["t"]
            assert f["trace"][:t]==a["trace"][:t]==b["trace"][:t]
            new=b["edits"][1]["t"] if len(b["edits"])>1 else H
            assert b["trace"][:new]==f["trace"][:new]
            x=local(a,t);computed=[x,local(f,t)] if x is not None else None
        else:
            assert a["trace"]==b["trace"]==f["trace"];computed=None
        assert e["local"]==computed
        d0,d1=signed(a,b)[0],signed(a,f)[0]
        summary["starts"]+=1
        summary["edits"]+=bool(b["edits"])
        summary["repeated_edit"]+=len(b["edits"])>1
        summary["later_compensates"]+=-1 in d1 and -1 not in d0
        event=dict(seed=z["seed"],start=e["id"],edits=len(b["edits"]),induced_fail=-1 in d0,first_alone_harm=-1 in d1,
                   surgery=False,real_removal_help=False,real_removal_harm=False,first_short_no_harm_despite_long=False)
        if -1 in d0:
            summary["repeated_harm"]+=1
            summary["first_harm"]+=(-1 in d1)
            summary["later_required"]+=(-1 not in d1)
            if -1 in d1 and computed is not None:
                summary["first_harm_local_seen"]+=1
                event["first_short_no_harm_despite_long"]=not any(u and not v for u,v in zip(*computed))
                summary["first_local_did_not_show_harm"]+=event["first_short_no_harm_despite_long"]
            used={tuple(q["ctx"]):q["t"] for q in b["edits"]}
            failures.update(used.keys())
            selected=sorted(used,key=lambda r:(len(effects[r]),-failures[r],-used[r],r))[0]
            m=e["minus"];assert tuple(m["omit"])==selected
            rest={r:s for r,s in rows.items() if r!=selected}
            exact=m["actual"];track(exact,rep,uid(base,rest),rest);track_cost("subtract",exact)
            assert exact["initial"]==b["initial"]
            d,mark=signed(b,exact);assert list(d)==m["delta"]
            effects[selected].append(mark)
            event.update(surgery=True,real_removal_help=mark>0,real_removal_harm=mark<0)
            summary["remove_help"]+=mark>0;summary["remove_harm"]+=mark<0
        else:assert e["minus"] is None
        info.append(event)
    keepers=[k for k,r in sorted(effects.items()) if 1 in r and -1 not in r]
    chosen=sorted(failures,key=lambda r:(-failures[r],r))[:len(keepers)]
    assert z["revisions"]=={"factual":[list(v) for v in keepers],"exposure":[list(v) for v in chosen]}
    summary["different_revisions"]+=set(keepers)!=set(chosen)
    summary["removed_each"]+=len(keepers);summary["any_removal"]+=bool(keepers)
    roles={"baseline":{},"repeated":rows,"factual":{a:b for a,b in rows.items() if a not in keepers},"exposure":{a:b for a,b in rows.items() if a not in chosen}}
    for m in ("factual","exposure"):
        f=[v for r in z["validation"] for v in signed(r["out"]["baseline"],r["out"][m])[0]]
        kept=1 in f and -1 not in f;assert z["kept"][m]==kept
        roles[m+"_retained"]=roles[m] if kept else {}
        summary["kept_"+m]+=kept
    checks={k:uid(base,r) for k,r in roles.items()}
    assert checks==z["actors"]
    for phase in ("validation","held"):
        for e in z[phase]:
            assert 90101<=e["map"]<=90108 if phase=="validation" else 90109<=e["map"]<=90112
            dd={}
            for k,q in e["out"].items():
                stamp=checks[k];track(q,rep,stamp,roles[k]);track_cost(phase,q)
                if stamp in dd:assert dd[stamp]==q
                else:dd[stamp]=q
                s,g=signed(e["out"]["baseline"],q)[0]
                traj.append(dict(seed=z["seed"],episode=e["id"],phase=phase,role=k,survival=q["req"][0],pick=q["req"][1],
                                 body_applied=sum(len(k["plan"])>1 for k in q["edits"]),survival_delta=s,pick_delta=g))
    return c,summary,info,traj

def main():
    O.mkdir()
    x=[];y=[];c=Counter();summary=Counter()
    with ProcessPoolExecutor(max_workers=6) as pool:
        for rec,s,n,k in pool.map(verify,sorted((D/"data").glob("*.gz")),chunksize=1):
            c.update(rec);summary.update(s);x+=n;y+=k
    actual=json.loads((D/"native.json").read_bytes());assert actual["counts"]==c
    inputs=json.loads((D/"start.json").read_bytes())["inputs"];assert all(sha(Path(p))==v for p,v in inputs.items())
    for k,rows in (("case",x),("whole",y)):
        with (O/(k+".csv")).open("x",encoding="utf8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    f=defaultdict(Counter)
    for e in y:f[e["phase"],e["role"]].update(survival=int(e["survival"]),pick=int(e["pick"]),actual_multi=e["body_applied"],
        n=1,save=e["survival_delta"]==1,harm=e["survival_delta"]==-1)
    total={k:{a:v for (b,a),v in f.items() if b==k} for k in ("validation","held")}
    out=dict(actual_counters=c,diagnostic=summary,results=total,pins=len(inputs))
    with (O/"summary.json").open("x",encoding="utf8") as h:json.dump(out,h,indent=2)
    print(json.dumps(summary))
if __name__=="__main__":main()
