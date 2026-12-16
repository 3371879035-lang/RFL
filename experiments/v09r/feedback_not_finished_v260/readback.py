"""Check chronological observed events, proof space and whole write; no gameplay/learner import."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import csv,gzip,hashlib,json

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/"compose_from_practice_v259"
C=json.loads((HERE/"contract.json").read_bytes())
H=C["deadline"]; D=HERE/"run1";O=HERE/"analysis1"
METHODS=C["methods"]; ARCH=None

def load(p):
    with gzip.open(p,"rt",encoding="utf8") as f:return json.load(f)
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def part(t,age):
    y=[];r=t["at"]+age
    for k in ("A","Q"):
        v=t[k][:age]
        hit=bool(t["already"] or any(p[3]>0 for p in v))
        fail=bool(v and v[-1][-2])
        stop=fail or r>=H or bool(v and v[-1][-1])
        y.append((0 if fail else 1 if stop else None, 1 if hit else 0 if stop else None))
    return y
def effect(t,age):
    a,b=part(t,age)
    return [None if x is None or y is None else y-x for x,y in zip(a,b)]
def local(t):
    h=min(C["opportunities"]["shared_age"],H-t["at"])
    a,b=[(not t[k][:h][-1][-2],t["already"] or any(v[3] for v in t[k][:h])) for k in ("A","Q")]
    return [int(y)-int(x) for x,y in zip(a,b)]
def flags(v):
    return -1 if -1 in v else 1 if 1 in v and None not in v else 0
def key(r,o):
    a=o["atoms"]
    return [o["x"],*(int(2*(a[i]-(a[j] if j!=-1 else 0))<=t) for i,j,t in r)]
def uid(base,rows):
    return hashlib.sha256(json.dumps([base,[[r["ctx"],r["program"]] for r in rows]],separators=(",",":")).encode("ascii")).hexdigest() if rows else base
def result_delta(a,b):
    return [int(y)-int(x) for x,y in zip(a["req"],b["req"])]
def trace_verify(rows,clock,elapsed,after_edits=None):
    assert not any(a[-2] or a[-1] for a in rows[:-1])
    assert 0<=len(rows)<=elapsed and clock+elapsed<=H
    if len(rows)<elapsed:assert rows[-1][-2] or rows[-1][-1]
    if after_edits is not None:
        seen={n:t for n,t,b in after_edits}
        assert len(seen)==len(after_edits)
        for n,t,b in after_edits:
            assert rows[n][0]==(b%8+t%8)%8+(t//8)*8
    cooldown=0
    for a in rows:
        if a[0]>=8:assert cooldown==0;cooldown=32
        cooldown=max(0,cooldown-1)
def tcost(t,x,y):
    return sum(len(t[r][x:y]) for r in ("A","Q"))
def alive(t,h):
    if h+t["at"]>=H:return 0
    return sum(not (t[r][:h] and (t[r][:h][-1][-1] or t[r][:h][-1][-2])) for r in ("A","Q"))

def teaching():
    global ARCH
    if ARCH is not None:return ARCH
    out={}
    for p in sorted((OLD/"followup"/"run1"/"data").glob("*.gz")):
        j=load(p)
        for r in j["feedback"]:
            l,k=[r[z] for z in ("ordinary","first_only")]
            if not k["edits"]:continue
            q=k["edits"][0];age=q["t"];s,u=l["trace"][age:],k["trace"][age:]
            t=dict(A=s,Q=u,at=age,ctx=q["ctx"],already=any(i[3] for i in l["trace"][:age]),script=q["plan"],age=max(len(s),len(u)))
            assert None not in effect(t,t["age"])
            out[f'{j["seed"]}/{r["id"]}']=t
    ARCH=out;return out

def profile(t,h):
    v=[[(x,x) if x is not None else (0,1) for x in p] for p in part(t,h)]
    obs=[t[k][:h] for k in ("A","Q")]
    g=0
    if len(obs[0])==len(obs[1])==h:
        g=max(abs(obs[0][-1][i]-obs[1][-1][i]) for i in (1,2))//5
    return ((H-t["at"]-h)//16,v,g,any(n>=8 for n in t["script"]),len(t["script"])>1,t["ctx"][0])

def metric(u,v):
    return (abs(u[0]-v[0])+2*sum(x!=y for x,y in zip(u[1],v[1]))+min(3,abs(u[2]-v[2]))
            +(u[3]!=v[3])+(u[4]!=v[4])+.5*(u[5]^v[5]).bit_count())

def audit(file):
    z=load(file);s=z["seed"];rep=z["rep"];shared=z["shared"];oracle=z["oracle"];ps=z["prefix"]
    old=load(OLD/"run1"/"data"/f"{25959100+s-C['seed_start']}.json.gz")
    assert z["baseline"]==old["base"] and z["entries"]==old["policies"]["compose"] and z["rep"]==old["rep"]
    eset={tuple(k["ctx"]):k["program"] for k in z["entries"]}
    n=Counter(seeds=1,ordinary_prefixes=len(ps),ordinary_prefix_steps=sum(p["step_count"] for p in ps),
              shared_matches=len(shared),shared_short_steps=sum(t["age"] and tcost(t,0,t["age"]) for t in shared.values()))
    cnt=Counter(cases=len(shared));ranks=Counter();rows=[];whole=[];compiled={}
    for p in ps:
        i=str(p["id"]);rows0=p["execution"]
        assert len(rows0)==p["step_count"] and 90101<=p["map"]<=90108
        trace_verify(rows0,0,p["step_count"])
        if i not in shared:
            assert not p["matched"] and p["observed"] is None and (len(rows0)==H or rows0[-1][-2] or rows0[-1][-1])
            continue
        q=shared[i];e=oracle[i]
        assert p["matched"] and q["at"]==p["step_count"] and q["already"]==any(r[3] for r in rows0)
        assert q["ctx"]==key(rep,p["observed"]) and eset[tuple(q["ctx"])]==q["script"] and q["age"]<=20
        assert q["age"]==min(20,e["age"])
        for a in ("A","Q"):
            trace_verify(e[a],e["at"],e["age"])
            assert q[a]==e[a][:q["age"]]
        assert not alive(e,e["age"]) and e["additional_steps"]==tcost(e,q["age"],e["age"])
        d0=effect(q,q["age"]);d1=effect(e,e["age"]);l=local(q)
        assert None not in d1 and all(x is None or x==y for x,y in zip(d0,d1))
        cnt["open_after_short"]+=None in d0
        cnt["short_changed"]+=l!=d1
        cnt["late_harm"]+=-1 not in l and -1 in d1
        cnt["late_help"]+=1 not in l and flags(d1)==1
        cnt["short_qualified_later_harm"]+=flags(l)==1 and -1 in d1
        cnt["final_no_harm_support"]+=flags(d1)==1
    n["isolated_endpoint_steps"]=sum(p["additional_steps"] for p in oracle.values())
    assert set(shared)==set(oracle)
    history=teaching();assert len(history)==z["archive_cases"]
    for method,v in z["methods"].items():
        state={i:t["age"] for i,t in shared.items()}
        code={str(i):n for n,i in enumerate(z["order"])}
        assert set(code)==set(state)
        remaining=v["budget"];obs=dict(history)
        for i,h in state.items():
            if None not in effect(shared[i],h):obs[f"current/{s}/{i}"]=shared[i]
        cache={}
        def frames(age,look):
            k=age,look
            if k in cache:return cache[k]
            q=[]
            for label,r in obs.items():
                if r["age"]<age:continue
                before=effect(r,age)
                if None not in before:continue
                j=min(r["age"],age+look)
                cost=tcost(r,age,j)
                if cost:q.append((label,profile(r,age),before,effect(r,j),cost))
            cache[k]=q
            return q
        def forecast(i,d):
            r=oracle[i];age=state[i];c=alive(r,age);u=profile(r,age)
            h=effect(r,age)
            nn=sorted(frames(age,d),key=lambda k:(metric(k[1],u),k[0]))[:16]
            x,y=[],[]
            for j in range(2):
                sample=[v[3][j] for v in nn if v[2][j] is None]
                x.append((sum(k not in (None,0) for k in sample)+.25)/(len(sample)+1) if h[j] is None else 0.)
                y.append((sum(k is not None for k in sample)+.5)/(len(sample)+1) if h[j] is None else 0.)
            j=max((k for k in range(2) if h[k] is None),key=lambda p:(x[p],y[p],-p))
            exp=(sum(q[-1] for q in nn)+d*c)/(len(nn)+1)
            return (x[j]/exp,y[j]/exp,sum(y)/exp),dict(focus=j,p_signed=x,p_certificate=y,expected_cost=exp,refs=[p[0] for p in nn])
        for a in v["probes"]:
            i=str(a["case"]);p=oracle[i];h=state[i];d=a["request"];grow=a["actual"];spend=a["cost"]
            picks=[r for r,k in state.items() if 0<alive(oracle[r],k)<=remaining]
            assert i in picks
            def permitted(i,r):return min(r,H-oracle[i]["at"]-state[i],remaining//alive(oracle[i],state[i]))
            if method=="learned":
                all_choices=[]
                for j in picks:
                    for r in {permitted(j,k) for k in C["budget"]["learned_requests"]}:
                        k,log=forecast(j,r)
                        all_choices.append((k,-code[j],-r,j,r,log))
                u=max(all_choices,key=lambda j:j[:3])
                assert (i,d,a["why"])==u[3:]
                ranks["used_long_request"]+=d>8;ranks["focus_pickup"]+=a["why"]["focus"]==1
            else:
                j=min(picks,key=lambda i:(state[i] if method=="spread" else 0,code[i]))
                assert i==j and d==permitted(i,8) and a["why"] is None
            assert h==a["age"] and 0<grow<=d and spend==tcost(p,h,h+grow)
            assert h+grow==min(h+d,p["age"])
            state[i]+=grow;remaining-=spend
            assert remaining>=0 and list(a["before"])==effect(p,h) and list(a["after"])==effect(p,state[i])
            if method=="learned" and not alive(p,state[i]):
                obs[f"current/{s}/{i}"]={**p,"age":state[i]};cache.clear()
        assert remaining+v["spent"]==v["budget"]
        if remaining:assert all(alive(oracle[i],h)==0 or alive(oracle[i],h)>remaining for i,h in state.items())
        n[method+"_requests"]=len(v["probes"]);n[method+"_steps"]=v["spent"]
        delta={}
        for i,h in state.items():
            t=v["rows"][i];p=oracle[i];q=shared[i]
            assert t["age"]==h and all(t[r]==p[r][:h] for r in ("A","Q"))
            delta[i]=effect(t,h)
            before=effect(q,q["age"]);after=delta[i];lf=local(q);rf=effect(p,p["age"])
            rows.append(dict(seed=s,method=method,case=int(i),before=before,after=after,short=lf,final=rf,extra_age=h-q["age"],
                exact_added=sum(x is None and y is not None for x,y in zip(before,after)),
                signed_added=sum(x is None and y not in (None,0) for x,y in zip(before,after)),
                harm_added=sum(x is None and y==-1 for x,y in zip(before,after)),
                help_added=sum(x is None and y==1 for x,y in zip(before,after)),
                novel_short_contradiction=sum(x is None and y is not None and y!=l for x,y,l in zip(before,after,lf))))
        compiled[method]=delta
    compiled["short"]={i:local(t) for i,t in shared.items()}
    actors={"baseline":[]};proposals=[]
    for m,v in compiled.items():
        keys={tuple(shared[i]["ctx"]) for i,d in v.items() if flags(d)==1}
        keys-={tuple(shared[i]["ctx"]) for i,d in v.items() if -1 in d}
        assert z["compiled"][m]==[list(k) for k in sorted(keys)]
        actors[m]=[e for e in z["entries"] if tuple(e["ctx"]) in keys]
        candidate=[]
        for e in z["validation"]:candidate+=result_delta(e["out"]["baseline"],e["out"][m])
        keep=-1 not in candidate and 1 in candidate;assert z["retained"][m]==keep
        actors[m+"_retained"]=actors[m] if keep else []
        proof=[effect(v,v["age"]) for v in oracle.values() if tuple(v["ctx"]) in keys]
        proposals.append(dict(seed=s,method=m,clauses=len(keys),keep=keep,
                             final_positive_matches=sum(flags(q)==1 for q in proof),
                             actual_harming_matches=sum(-1 in q for q in proof)))
    sig={m:uid(z["baseline"],v) for m,v in actors.items()};assert sig==z["actors"]
    for phase in ("validation","held"):
        for e in z[phase]:
            assert 90101<=e["map"]<=90108 if phase=="validation" else 90109<=e["map"]<=90112
            by={};w=e["out"];b=w["baseline"]
            for r,u in w.items():
                n[phase+"_rollouts"]+=1;n[phase+"_steps"]+=u["steps"]
                assert u["actor"]==sig[r] and u["initial"]==b["initial"] and u["steps"]==len(u["trace"])
                if sig[r] in by:assert by[sig[r]]==u
                else:by[sig[r]]=u
                trace_verify(u["trace"],0,u["steps"],u["forced_slots"])
                last=-20;proof=[]
                for x in u["edits"]:
                    item=next(z for z in actors[r] if z["ctx"]==key(rep,x["obs"]))
                    assert item["program"]==x["plan"] and x["ctx"]==item["ctx"] and x["t"]>=last+20
                    last=x["t"]
                    proof.extend([[last+i,a] for i,a in enumerate(x["plan"]) if last+i<u["steps"]])
                assert [v[:2] for v in u["forced_slots"]]==proof
                assert u["req"]==[not u["trace"][-1][-2] and (u["steps"]==128 or u["trace"][-1][-1]),any(a[3]>0 for a in u["trace"])]
                g=result_delta(b,u);whole.append(dict(seed=s,phase=phase,episode=e["id"],role=r,survive=u["req"][0],pickup=u["req"][1],changes=len(u["edits"]),
                  survival_delta=g[0],pickup_delta=g[1]))
    return n,rows,whole,proposals,cnt,ranks

def main():
    O.mkdir();n=Counter();cnt=Counter();ranks=Counter();allrows=[];whole=[];actors=[]
    with ProcessPoolExecutor(max_workers=C["resources"]["workers"]) as ex:
        for c,r,w,p,i,q in ex.map(audit,sorted((D/"data").glob("*.gz")),chunksize=1):
            n.update(c);cnt.update(i);ranks.update(q);allrows+=r;whole+=w;actors+=p
    native=json.loads((D/"native.json").read_bytes())
    assert n==native["counts"] and sum(v for k,v in n.items() if k.endswith("_steps"))==native["physical_env_steps"]
    pins=json.loads((D/"start.json").read_bytes())["inputs"];assert all(sha(Path(k))==v for k,v in pins.items())
    for name,rows in (("facts",allrows),("whole",whole),("compiled",actors)):
        with (O/(name+".csv")).open("x",encoding="utf8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    arms={}
    for m in METHODS:
        q=[r for r in allrows if r["method"]==m];t=[r for r in actors if r["method"]==m]
        arms[m]={key:sum(r[key] for r in q) for key in ("exact_added","signed_added","harm_added","help_added","novel_short_contradiction")}
        arms[m].update(full_new=sum(None in r["before"] and None not in r["after"] for r in q),
            certified_usable=sum(flags(r["after"])==1 for r in q),found_late_harm=sum(-1 not in r["short"] and -1 in r["after"] for r in q),
            found_late_help=sum(1 not in r["short"] and flags(r["after"])==1 for r in q),
            clauses=sum(r["clauses"] for r in t),retentions=sum(r["keep"] for r in t))
    phases=defaultdict(Counter)
    for r in whole:phases[r["phase"],r["role"]].update(n=1,survive=int(r["survive"]),pickup=int(r["pickup"]),edits=r["changes"],
                                                       new_survive=int(r["survival_delta"]==1),lost_survive=int(r["survival_delta"]==-1))
    summary=dict(cost=n,cohort=cnt,proof=arms,learned_inquiry=ranks,
                 outcome={p:{r:v for (q,r),v in phases.items() if q==p} for p in ("held","validation")},pins=len(pins))
    with (O/"summary.json").open("x",encoding="utf8") as f:json.dump(summary,f,indent=2)
    print(json.dumps(dict(cohort=cnt,proof=arms,checked_full=len(whole),inputs=len(pins))))
if __name__=="__main__":main()
