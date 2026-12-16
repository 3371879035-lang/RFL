"""Read back recorded actions, evidence and exact whole-object adoption; no simulator/learner import."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import csv,gzip,hashlib,json

HERE=Path(__file__).resolve().parent
V258=HERE.parent/"observe_from_effects_v258"
O=HERE/"analysis1";D=HERE/"run1"
C=json.loads((HERE/"contract.json").read_bytes())
METHODS=C["methods"]

def openz(p):
    with gzip.open(p,"rt",encoding="utf8") as f:return json.load(f)

def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def key(x,rep):
    a=x["atoms"]
    return (x["x"],*(int(2*(a[i]-(a[j] if j!=-1 else 0))<=t) for i,j,t in rep))

def signed(p,q):
    d=tuple(int(b)-int(a) for a,b in zip(p["req"],q["req"]))
    return d,(-1 if any(n<0 for n in d) else int(any(n>0 for n in d)))

def fragment(toks,rows,forced):
    m=[i for i,t in enumerate(toks) if t>=8]
    r=[i for i,q in enumerate(rows[:len(toks)]) if q[3]]
    n=max(forced,1+min(m or r or [0]))
    return tuple(toks[:n])

def path(o,n):
    t=o["trace"]
    assert 0<len(t)==o["steps"]<=n and not any(any(k[-2:]) for k in t[:-1])
    assert o["captured"]==t[-1][-2]
    assert o["got"]==sum(k[3] for k in t) and o["req"]==[not o["captured"] and (len(t)==n or t[-1][-1]),o["got"]>0]
    by={a[0]:(a[1],a[2]) for a in o["forced_slots"]}
    for i,(token,base) in by.items():
        assert 0<=i<len(t) and 0<=token<16 and 0<=base<16 and base//8==token//8
        assert t[i][0]==8*(token//8)+((base%8+token%8)%8)
    assert o["tokens"]==[by[i][0] if i in by else (8 if k[0]>=8 else 0) for i,k in enumerate(t[:5])]
    cooldown=0
    for row in t:
        if row[0]>=8:assert cooldown==0;cooldown=32
        cooldown=max(0,cooldown-1)

def actual_prefix(o,recipe):
    assert o["forced"]==min(o["steps"],len(recipe))
    assert not o["edits"] and len(o["forced_slots"])==o["forced"]
    assert [x[1] for x in o["forced_slots"]]==list(recipe)[:o["forced"]]
    assert [x[0] for x in o["forced_slots"]]==list(range(o["forced"]))

def audit(p):
    z=openz(p);seed=z["seed"];base=z["base"];rep=z["rep"];info=z["input"]
    w0=V258/"run1"/"data"/info["base_cases"]
    w1=V258/"followup"/"run1"/"data"/info["aligned_cases"]
    assert sha(w0)==info["base_sha"] and sha(w1)==info["aligned_sha"]
    frozen=openz(w0)["actors"]["retained"]
    hist=openz(w1);assert frozen["representation"]==rep and frozen["digest"]==base==hist["source"]["actor"]
    archive=[]
    for p0 in hist["events"]:
        if (s:=p0["rehearsal"]) is None:continue
        b=s["variants"]["actual_A"]
        for side,other in (("p","q"),("q","p")):
            t=b[side]["trace"];n=[8 if q[0]>=8 else 0 for q in t[:5]]
            program=fragment(n,t,1);ctx=key(s["obs"],rep)
            archive.append(dict(src=f'a/{p0["id"]}/{side}',ctx=list(ctx),seq=list(program),y=signed(b[other],b[side])[1]))
    assert archive==z["archive"]
    starters={v["src"]:(tuple(v["ctx"]),tuple(v["seq"]),v["y"]) for v in archive}
    records={n:dict(starters) for n in METHODS}
    tried={n:{n[1] for n in starters.values()} for n in METHODS}
    stats={n:defaultdict(list) for n in METHODS}
    c=Counter(seeds=1,ordinary_captures=0);actions=[];apps=[]
    def count(tag,ob):
        c[tag+"_rollouts"]+=1;c[tag+"_steps"]+=ob["steps"]
    def register(arm,ref,ctx,s,base,full,head):
        d,a=signed(base,full);f,h=signed(head,full)
        stored=fragment(full["tokens"],full["trace"],full["forced"])
        records[arm][ref]=(ctx,stored,a)
        tried[arm].update([s,stored])
        stats[arm][ctx,s].append((ref,a,h,full["forced"]==len(s)))
        return list(d),list(f),a,h
    nca=0
    for item in z["events"]:
        out=item["ordinary"];path(out,128);count("ordinary",out)
        assert out["actor"]==base and not out["forced_slots"]
        d=item["diagnosis"];assert bool(d)==out["captured"]
        if d is None:continue
        c["ordinary_captures"]+=1;nca+=1
        at=d["at"];e=item["id"];ctx=key(d["obs"],rep)
        assert tuple(d["ctx"])==ctx and at<out["steps"]
        r,sc=d["anchor"],d["scout"]
        q=d["scouted"]
        assert r["trace"]==out["trace"][at:at+20] and 0<=q<16
        for x in (r,sc):path(x,20);count("shared",x);assert x["actor"]==base
        actual_prefix(r,());actual_prefix(sc,(q,))
        for arm,L in d["arms"].items():
            register(arm,f"r/{e}",ctx,(q,),r,sc,sc)
            assert len(L)==2
            first=None
            for j,w in enumerate(L):
                g=w["proposed"];s=tuple(g["program"]);f,h=w["full"],w["head"]
                assert 1<=len(s)<=5 and all(0<=a<16 for a in s) and sum(a>=8 for a in s)<=1 and s!=first
                first=s
                for o,v in ((f,s),(h,s[:1])):
                    path(o,20);count("candidate_head",o);actual_prefix(o,v)
                    assert o["actor"]==base and o["initial"]==r["initial"]
                assert f["trace"][0]==h["trace"][0] and (len(s)>1 or f==h)
                tag=g["kind"];links=g["links"]
                if tag=="splice":
                    assert j==1 and arm!="single" and len(links)==2 and links[0][0]!=links[1][0] and s not in tried[arm]
                elif tag=="echo":assert len(links)==1
                else:assert tag=="atom" and len(s)==1 and not links
                if links:
                    out2=()
                    for u,start,end in links:
                        _,p2,value=records[arm][u]
                        assert value>0 and 0<=start<end<=len(p2)
                        out2+=p2[start:end]
                    assert out2==s
                assert w["ref"]==f"{arm}/{e}/{j}"
                d0,d1,pos,add=register(arm,w["ref"],ctx,s,r,f,h)
                assert w["vs_A"]==d0 and w["vs_first"]==d1
                actions.append(dict(seed=seed,episode=e,method=arm,ref=w["ref"],tag=tag,length=len(s),seq=str(list(s)),actual_different=f["trace"]!=h["trace"],
                   sign_vs_A=pos,sign_vs_head=add,complete=f["forced"]==len(s),decision_t=at))
    entries={}
    states={}
    for method,d in stats.items():
        can=defaultdict(list)
        for (ctx,s),t in d.items():
            add=[ref for ref,a,b,o in t if b==1 and o]
            pos=[ref for ref,a,b,o in t if a==1 and o]
            if pos and all(a!=-1 and (len(s)==1 or b!=-1) for _,a,b,_ in t) and (len(s)==1 or add):
                can[ctx].append((s,sorted(pos),sorted(add)))
        e=[(ctx,min(z,key=lambda p:(-len(p[1]),len(p[0]),p[0]))) for ctx,z in sorted(can.items())]
        expected=[dict(ctx=list(ctx),program=list(v[0]),positives=v[1],tail=v[2]) for ctx,v in e]
        assert expected==z["policies"][method]
        entries[method]={tuple(q["ctx"]):tuple(q["program"]) for q in expected}
        states[method]=(len(expected),sum(len(v["program"])>1 for v in expected))
    entries["baseline"]={}
    choose={}
    for method in METHODS:
        plus=[];minus=[]
        for t in z["validation"]:
            d,_=signed(t["out"]["baseline"],t["out"][method])
            plus.extend([[t["id"],i] for i,x in enumerate(d) if x==1])
            minus.extend([[t["id"],i] for i,x in enumerate(d) if x==-1])
        keep=bool(plus and not minus)
        entries[method+"_retained"]=entries[method] if keep else {}
        choose[method]=dict(seed=seed,method=method,entries=states[method][0],multi_entries=states[method][1],
                            retained=keep,repaired=len(plus),new_failures=len(minus),lifetime=any(len(a)>1 for a in entries[method+"_retained"].values()))
        assert z["retention"][method]==dict(keep=keep,support=plus,refute=minus,identity=z["actors"][method+"_retained"])
    actors={r:(hashlib.sha256(json.dumps([base,list(e.items())],separators=(",",":")).encode("ascii")).hexdigest()
              if e else base) for r,e in entries.items()}
    assert actors==z["actors"]
    for phase in ("validation","held"):
        for t in z[phase]:
            b=t["out"]["baseline"];seen={}
            assert 90101<=t["map"]<=90108 if phase=="validation" else 90109<=t["map"]<=90112
            for role,u in t["out"].items():
                path(u,128);count("trial" if phase=="validation" else "held",u)
                actor=actors[role];assert actor==u["actor"] and b["initial"]==u["initial"] and u["forced"]==0
                if actor in seen:assert u==seen[actor]
                else:seen[actor]=u
                cs=[];i=-20
                for q in u["edits"]:
                    seq=entries[role][key(q["obs"],rep)]
                    t0=q["t"];assert t0>=i+20 and tuple(q["plan"])==seq;i=t0
                    cs.extend((t0+j,v) for j,v in enumerate(seq) if t0+j<u["steps"])
                assert cs==[(a,b) for a,b,c in u["forced_slots"]]
                ds,sg=signed(b,u)
                apps.append(dict(seed=seed,phase=phase,episode=t["id"],role=role,steps=u["steps"],survival=u["req"][0],
                  pick=u["req"][1],got=u["got"],ds_survival=ds[0],ds_pick=ds[1],applied=len(u["edits"]),
                  multistep=sum(len(q["plan"])>1 for q in u["edits"]),trace_changed=u["trace"]!=b["trace"]))
    assert c["candidate_head_rollouts"]==12*nca
    return c,actions,apps,list(choose.values())

def main():
    O.mkdir();a=[];b=[];e=[];c=Counter()
    with ProcessPoolExecutor(max_workers=C["resources"]["workers"]) as pool:
        for count,j,k,l in pool.map(audit,sorted((D/"data").glob("*.gz")),chunksize=1):
            c.update(count);a+=j;b+=k;e+=l
    native=json.loads((D/"native.json").read_bytes());assert c==native["counts"]
    pins=json.loads((D/"start.json").read_bytes())["inputs"];assert all(sha(Path(p))==v for p,v in pins.items())
    for name,rows in (("prefixes",a),("whole",b),("write",e)):
        with (O/(name+".csv")).open("x",encoding="utf8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    q={m:{} for m in METHODS}
    for arm in METHODS:
        rows=[y for y in a if y["method"]==arm];m=q[arm];v=[y for y in rows if y["length"]>1]
        m.update(tested=len(rows),multistep=len(v),splices=sum(y["tag"]=="splice" for y in rows),after_first_trajectory_diff=sum(y["actual_different"] for y in v),
                 tail_pure_help=sum(y["sign_vs_head"]==1 for y in v),tail_harm=sum(y["sign_vs_head"]==-1 for y in v),
                 both_pure_help=sum(y["sign_vs_A"]==y["sign_vs_head"]==1 for y in v),
                 positive_body=sum(y["sign_vs_A"]==1 for y in rows),negative_body=sum(y["sign_vs_A"]==-1 for y in rows),
                 kept=sum(x["retained"] for x in e if x["method"]==arm),included_multistep=sum(x["lifetime"] for x in e if x["method"]==arm))
    whole=defaultdict(Counter)
    for x in b:
        whole[x["phase"],x["role"]].update(n=1,survival=int(x["survival"]),pick=int(x["pick"]),steps=x["steps"],applied=x["applied"],multistep=x["multistep"],
            survival_saved=int(x["ds_survival"]>0),survival_lost=int(x["ds_survival"]<0),pickup_saved=int(x["ds_pick"]>0),pickup_lost=int(x["ds_pick"]<0))
    report=dict(physical=c,raw_checked=len(a),long_checked=len(b),pin_count=len(pins),methods=q,
       whole={p:{m:q for (r,m),q in whole.items() if r==p} for p in ("validation","held")})
    with (O/"summary.json").open("x",encoding="utf8") as w:json.dump(report,w,ensure_ascii=False,indent=2)
    print(json.dumps(dict(prefix_trials=len(a),whole=len(b),checked_input=len(pins))))
if __name__=="__main__":main()
