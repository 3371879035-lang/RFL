"""Read only; reconstruct action provenance, estimator and whole-object outcome."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from math import log
from pathlib import Path
import csv,gzip,json,hashlib,sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from assess import key, model, check_trail, d, label, sign, close
O=HERE/"analysis1";D=HERE/"run1"
C=json.loads((HERE/"contract.json").read_bytes())

def load(p):
    with gzip.open(p,"rt",encoding="utf8") as f:return json.load(f)

def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def audit(path):
    z=load(path);seed=z["seed"];s=z["source"];ref=ROOT/"run1"/"data"/f'{s["seed"]}.json.gz'
    assert sha(ref)==s["sha256"]
    history=load(ref);tag=history["actors"]["retained"]
    assert tag["digest"]==s["actor"]
    rep=tag["representation"]
    old=history["warm"]+[x for w in history["waves"] for x in w["outcomes"]]
    prior=model(old,rep)
    rows={k:[] for k in ("walk","actual_A")}
    c=Counter(base_seeds=1);summ=Counter();records=[];roll=[]
    def predict(o,r):
        cell=key(o,rep)
        counts=Counter(x[-1] for x in r if key(x[1],rep)==cell)
        return [(counts[j]+2*p)/(sum(counts.values())+2) for j,p in enumerate(prior(o))]
    for e in z["events"]:
        r=e["normal"];c["ordinary"]+=1;c["ordinary_steps"]+=r["steps"]
        check_trail(r,128)
        a=e["rehearsal"]
        assert bool(a)==r["captured"]
        if a is None:continue
        c["captured"]+=1
        o=a["obs"];at=a["at"];x=a["first"];assert x==r["trace"][at][0]
        gt=None;before={};after={};ds={}
        for role,v in a["variants"].items():
            bb=[]
            for i,branch in enumerate(("p","q")):
                p=v[branch];check_trail(p,20);bb.append(p)
                assert p["trace"][0][0]==o["go"][i]
                ch={q["t"]:q for q in p["decisions"]}
                cool=0
                for t,b in enumerate(p["trace"]):
                    if t and role=="actual_A" and not cool:
                        call=ch[t];assert call["side"]==sign(prior(call["obs"]))
                        assert b[0]==call["obs"]["go"][call["side"]]
                    else:
                        assert t not in ch
                    if b[0]>=8:assert not cool;cool=32
                    cool=max(0,cool-1)
                c["rehearsal_rollouts"]+=1;c["rehearsal_steps"]+=p["steps"]
                if role=="walk":assert all(u[0]<8 for u in p["trace"][1:])
            ds[role]=d(*bb);assert ds[role]==v["delta"] and label(ds[role])==v["value"]
            before[role]=predict(o,rows[role])
            assert all(close(x,y) for x,y in zip(before[role],a["forecast_before"][role]))
            rows[role].append([e["id"],o,v["value"]])
            after[role]=predict(o,rows[role])
            assert all(close(x,y) for x,y in zip(after[role],a["forecast_after"][role]))
        walk,real=(a["variants"][q] for q in ("walk","actual_A"))
        assert real["p" if x<8 else "q"]["trace"]==r["trace"][at:at+20]
        assert walk["q"]["trace"]==real["q"]["trace"]
        yy=real["value"]
        summ["cases"]+=1;summ["changed_effect_kind"]+=walk["value"]!=yy
        summ["changed_typed_delta"]+=walk["delta"]!=real["delta"]
        summ["reversal"]+=abs(walk["value"]-yy)==2
        summ["later_flash_when_first_walk"]+=any(x[0]>=8 for x in real["p"]["trace"][1:])
        summ["action_conflict_before"]+=sign(before["walk"])!=sign(before["actual_A"])
        summ["action_conflict_after"]+=sign(after["walk"])!=sign(after["actual_A"])
        summ["nll_unchanged"]-=log(prior(o)[yy])
        summ["nll_walk"]-=log(before["walk"][yy])
        summ["nll_aligned"]-=log(before["actual_A"][yy])
        assert all(close(x,y) for x,y in zip(a["without_update"],prior(o)))
        records.append(dict(seed=seed,episode=e["id"],at=at,walk_label=walk["value"],aligned_label=yy,
            walk_survive_delta=walk["delta"][0],walk_pick_delta=walk["delta"][1],
            aligned_survive_delta=real["delta"][0],aligned_pick_delta=real["delta"][1],
            counterfactual_memory_diff_before=sign(before["walk"])!=sign(before["actual_A"]),
            counterfactual_memory_diff_after=sign(after["walk"])!=sign(after["actual_A"])))
    assert rows==z["update_tables"]
    who={"baseline":(tag["digest"],prior)}
    for k,n in (("walk","walk_edit"),("actual_A","aligned_edit")):
        data=rows[k]
        dg=hashlib.sha256(json.dumps([tag["digest"],data],separators=(",",":")).encode("ascii")).hexdigest()
        who[n]=dg,lambda o,data=data:predict(o,data)
    yes={n:[] for n in ("walk_edit","aligned_edit")};no={n:[] for n in yes}
    for e in z["trial"]:
        for n in yes:
            q=d(e["arms"]["baseline"],e["arms"][n])
            yes[n].extend([[e["id"],j] for j,v in enumerate(q) if v>0])
            no[n].extend([[e["id"],j] for j,v in enumerate(q) if v<0])
    for n,k in (("walk_edit","walk_retained"),("aligned_edit","aligned_retained")):
        g,l=yes[n],no[n];hit=bool(g and not l)
        summ["kept_"+n]=int(hit)
        who[k]=who[n] if hit else who["baseline"]
        assert z["retention"][n]==dict(adopt=hit,gain=g,loss=l,exact=who[k][0])
    for phase in ("trial","held"):
        for e in z[phase]:
            assert 90101<=e["map"]<=90108 if phase=="trial" else 90109<=e["map"]<=90112
            base=e["arms"]["baseline"];same={}
            assert len(set(tuple(s["initial"]) for s in e["arms"].values()))==1
            for n,r in e["arms"].items():
                dg,fun=who[n]
                assert dg==r["actor"]==z["actors"][n]["digest"]
                if dg in same:assert r==same[dg]
                else:same[dg]=r
                check_trail(r,128);cold=0
                lookup={a["t"]:a for a in r["decisions"]}
                for t,a in enumerate(r["trace"]):
                    assert (t in lookup)==(not cold)
                    if not cold:
                        x=lookup[t];p=fun(x["obs"])
                        assert all(close(a,b) for a,b in zip(p,x["p"])) and sign(p)==x["side"]
                        assert a[0]==x["obs"]["go"][x["side"]]
                    if a[0]>=8:assert not cold;cold=32
                    cold=max(0,cold-1)
                c[phase+"_rollouts"]+=1;c[phase+"_steps"]+=r["steps"]
                dd=d(base,r);roll.append(dict(seed=seed,episode=e["id"],phase=phase,actor=n,survived=r["req"][0],picked=r["req"][1],got=r["got"],
                    survival_delta=dd[0],pickup_delta=dd[1],changed=r["trace"]!=base["trace"]))
    return c,dict(seed=seed,**summ),records,roll

def main():
    O.mkdir();c=Counter();pairs=[];perseed=[];whole=[]
    with ProcessPoolExecutor(max_workers=6) as es:
        for z,s,p,r in es.map(audit,sorted((D/"data").glob("*.gz")),chunksize=1):
            c.update(z);pairs+=p;perseed.append(s);whole+=r
    n=json.loads((D/"native.json").read_bytes());assert n["counts"]==c
    pins=json.loads((D/"start.json").read_bytes())["inputs"]
    assert all(sha(Path(p))==d for p,d in pins.items())
    for name,r in (("continuations",pairs),("seeds",perseed),("whole",whole)):
        cols=list(dict.fromkeys(k for v in r for k in v))
        with (O/(name+".csv")).open("x",encoding="utf8",newline="") as f:
            w=csv.DictWriter(f,cols);w.writeheader();w.writerows(r)
    t=Counter()
    for r in perseed:t.update({k:v for k,v in r.items() if k!="seed"})
    logs={k:v/t["cases"] for k,v in t.items() if k.startswith("nll")}
    a=defaultdict(Counter)
    for x in whole:
        p=x["phase"];g=x["actor"];a[p,g].update(
            trials=1,survived=int(x["survived"]),picked=int(x["picked"]),got=x["got"],traces_changed=int(x["changed"]),
            new_survival=x["survival_delta"]==1,lost_survival=x["survival_delta"]==-1)
    info=dict(native=c,actual_readback=t,nll_per_failure=logs,
        seed_nll_comparison=dict(aligned_better=sum(x["nll_aligned"]<x["nll_walk"]-1e-12 for x in perseed),
            walk_better=sum(x["nll_walk"]<x["nll_aligned"]-1e-12 for x in perseed)),
        outcomes={p:{k:v for (p2,k),v in a.items() if p2==p} for p in ("trial","held")},source_pins=len(pins))
    with (O/"summary.json").open("x",encoding="utf8") as f:json.dump(info,f,indent=2)
    print(json.dumps(dict(cases=t["cases"],changed=t["changed_effect_kind"],fully_checked=len(whole),pins=len(pins))))
if __name__=="__main__":main()
