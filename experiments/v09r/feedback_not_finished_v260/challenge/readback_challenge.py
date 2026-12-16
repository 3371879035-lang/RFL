"""From receipts, rebuild which actual information justified a different inquiry."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import csv,json,sys
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from readback import load,sha,teaching,trace_verify,effect,local,alive,profile,metric,tcost,flags,key
C=json.loads((HERE/"contract.json").read_bytes())
D=HERE/"run1";O=HERE/"analysis1"

def verify(path):
    z=load(path);s=z["seed"];p=z["shared"];q=z["oracle"]
    parent=load(ROOT.parent/"compose_from_practice_v259"/"run1"/"data"/f"{25959100+s-C['seed_start']}.json.gz")
    assert z["entries"]==parent["policies"]["compose"] and parent["rep"]==z["rep"] and parent["base"]==z["base"]
    c=Counter(seeds=1,starts=len(z["prefix"]),prefix_steps=sum(len(v["trace"]) for v in z["prefix"]),matched=len(p),
              shared_steps=sum(tcost(v,0,20) for v in p.values()),isolated_steps=sum(v["additional"] for v in q.values()))
    views={tuple(v["ctx"]):v["program"] for v in z["entries"]}
    for v in z["prefix"]:
        i=str(v["id"]);trace_verify(v["trace"],0,len(v["trace"]))
        if i not in p:assert v["obs"] is None;continue
        assert p[i]["ctx"]==key(z["rep"],v["obs"]) and views[tuple(p[i]["ctx"])]==p[i]["script"]
        assert p[i]["at"]==len(v["trace"]) and p[i]["already"]==any(a[3] for a in v["trace"])
    expected={}
    for k in p:
        assert q[k]["additional"]==tcost(q[k],p[k]["age"],q[k]["age"]) and not alive(q[k],q[k]["age"])
        for r in ("A","Q"):
            trace_verify(q[k][r],q[k]["at"],q[k]["age"])
            assert p[k][r]==q[k][r][:p[k]["age"]]
        early=effect(p[k],p[k]["age"]);full=effect(q[k],q[k]["age"]);x=local(p[k])
        assert None not in full and all(a is None or a==b for a,b in zip(early,full))
        expected[k]=early,full,x
    by={str(k):i for i,k in enumerate(z["order"])};assert set(by)==set(p)
    got=[];kindles=[]
    for m,row in z["methods"].items():
        N={i:v["age"] for i,v in p.items()};remaining=row["budget"]
        evidence=dict(teaching());cache={}
        for i,v in p.items():
            if None not in expected[i][0]:evidence[f"current/{s}/{i}"]=v
        def archive(h,d):
            uk=h,d
            if uk in cache:return cache[uk]
            note=[]
            for a,b in evidence.items():
                if b["age"]<h:continue
                pre=effect(b,h)
                if None not in pre:continue
                upto=min(b["age"],h+d);cost=tcost(b,h,upto)
                if cost:note.append((a,profile(b,h),pre,effect(b,upto),cost,local(b)))
            cache[uk]=note;return note
        def compare(i,n):
            v=q[i];h=N[i];before=effect(v,h);profile0=profile(v,h);short=expected[i][2]
            def dist(r):
                return (metric(profile0,r[1])+(.75*sum(a!=b for a,b in zip(short,r[-1])) if m=="challenge" else 0.),r[0])
            neigh=sorted(archive(h,n),key=dist)[:16]
            choices={}
            for j in range(2):
                for_this=[k[3][j] for k in neigh if k[2][j] is None];d=len(for_this)+1
                if before[j] is None:
                    s0=(sum(b not in (None,0) for b in for_this)+.25)/d
                    s1=(sum(b is not None for b in for_this)+.5)/d
                    s2=(sum(b is not None and b!=short[j] for b in for_this)+.25)/d
                    choices[j]=(s2,s0,s1) if m=="challenge" else (s0,s1)
            j=max(choices,key=lambda k:(choices[k],-k))
            want=choices[j]
            cost=(sum(k[-2] for k in neigh)+n*alive(v,h))/(len(neigh)+1)
            result=dict(focus=j,refs=[r[0] for r in neigh])
            if m=="challenge":
                result.update(expect=list(want),cost=cost)
            else:
                result.update(expected_cost=cost,p_signed=[choices[k][0] if k in choices else 0. for k in range(2)],
                     p_certificate=[choices[k][1] if k in choices else 0. for k in range(2)])
                want=(*want,sum(v[1] for v in choices.values()))
            return tuple(f/cost for f in want),result
        for a in row["probes"]:
            i=str(a["case"]);h=N[i];h1=a["actual"];n=a["request"]
            opts=[k for k,t in N.items() if 0<alive(q[k],t)<=remaining]
            assert i in opts and h==a["age"]
            def clipped(k,u):return min(u,128-q[k]["at"]-N[k],remaining//alive(q[k],N[k]))
            if m=="deep":assert i==min(opts,key=by.get) and n==clipped(i,8) and a["why"] is None
            else:
                v=[]
                for j in opts:
                    for r in {clipped(j,n1) for n1 in (8,24)}:
                        scores,g=compare(j,r)
                        v.append((scores,-by[j],-r,j,r,g))
                o=max(v,key=lambda r:r[:3])
                assert (i,n,a["why"])==o[3:]
            assert h+h1==min(h+n,q[i]["age"]) and a["cost"]==tcost(q[i],h,h+h1)
            N[i]+=h1;remaining-=a["cost"];assert remaining>=0
            assert a["after"]==effect(q[i],N[i])
            if m!="deep" and not alive(q[i],N[i]):
                evidence[f"current/{s}/{i}"]=q[i];cache.clear()
        assert remaining+row["spent"]==row["budget"]
        assert all(alive(q[i],h)==0 or alive(q[i],h)>remaining for i,h in N.items())
        c[m+"_steps"]=row["spent"];c[m+"_requests"]=len(row["probes"])
        use=set();back=set()
        for i,v in row["rows"].items():
            h=N[i];assert h==v["age"] and all(v[r]==q[i][r][:h] for r in ("A","Q"))
            x=effect(v,h);p0,final,short=expected[i]
            if flags(x)==1:use.add(tuple(v["ctx"]))
            if -1 in x:back.add(tuple(v["ctx"]))
            got.append(dict(seed=s,method=m,case=int(i),end_complete=None in p0 and None not in x,
                 facts=sum(a is None and b is not None for a,b in zip(p0,x)),
                 signed_change=sum(a is None and b not in (0,None) for a,b in zip(p0,x)),
                 short_contradiction=sum(a is None and b is not None and b!=s for a,b,s in zip(p0,x,short)),
                 late_harm=-1 not in short and -1 in x,late_help=1 not in short and flags(x)==1))
        assert z["compiled"][m]==[list(v) for v in sorted(use-back)]
        y=[expected[i][1] for i in p if tuple(p[i]["ctx"]) in use-back]
        kindles.append(dict(seed=s,method=m,proposed_clauses=len(use-back),genuine_help_cases=sum(flags(v)==1 for v in y),
                             genuine_harm_cases=sum(-1 in v for v in y)))
    d,f=[z["methods"][x]["probes"] for x in ("challenge","learned")]
    note=dict(different_first_case=bool(d and f and d[0]["case"]!=f[0]["case"]),
              different_compiled_clauses=z["compiled"]["challenge"]!=z["compiled"]["learned"])
    return c,got,kindles,note

def main():
    O.mkdir();allr=[];w=[];tot=Counter();notes=Counter()
    with ProcessPoolExecutor(max_workers=C["workers"]) as e:
        for c,v,rr,tag in e.map(verify,sorted((D/"data").glob("*.gz")),chunksize=1):
            tot.update(c);allr+=v;w+=rr;notes.update(tag)
    r=json.loads((D/"native.json").read_bytes());assert tot==r["counts"]
    assert sum(v for k,v in tot.items() if k.endswith("_steps"))==r["physical_step_total"]
    pins=json.loads((D/"start.json").read_bytes())["inputs"];assert all(sha(Path(k))==v for k,v in pins.items())
    for k,v in (("facts",allr),("compiled",w)):
        with (O/(k+".csv")).open("x",encoding="utf8",newline="") as f:
            out=csv.DictWriter(f,fieldnames=list(v[0]));out.writeheader();out.writerows(v)
    summ={}
    for m in C["methods"]:
        p=[q for q in allr if q["method"]==m];z=[q for q in w if q["method"]==m]
        summ[m]={k:sum(q[k] for q in p) for k in ("end_complete","facts","signed_change","short_contradiction","late_harm","late_help")}
        summ[m].update({k:sum(q[k] for q in z) for k in ("proposed_clauses","genuine_help_cases","genuine_harm_cases")})
    with (O/"summary.json").open("x",encoding="utf8") as f:json.dump(dict(counts=tot,contrasts=notes,results=summ,pins=len(pins)),f,indent=2)
    print(json.dumps(dict(results=summ,contrasts=notes)))
if __name__=="__main__":main()
