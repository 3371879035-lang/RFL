"""Read the archived physical outcomes and relative-equation proofs without new environment calls."""
from collections import Counter,defaultdict
from itertools import combinations,product
from pathlib import Path
import gzip,hashlib,json,random
from relations import C,ARMS,V262

HERE=Path(__file__).resolve().parent
CODE=(1,0,2)
def load(p):return json.loads(p.read_bytes())
def stored(p):
    with gzip.open(p,"rt",encoding="utf8") as f:return json.load(f)
def check_pins(path):
    m=load(path/"native.json");assert m["exit"]==m["optimizer_steps"]==0
    pin=load(path/"start.json")["inputs"]
    assert len(pin)==m["inputs"]
    for n,h in pin.items():
        with Path(n).open("rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()==h
    return m
def dlt(a,b):return [int(v)-int(u) for u,v in zip(a,b)]
def kind(d):return 0 if -1 in d else 2 if 1 in d else 1
def atom(x,t):
    i,j,s=t
    return int((x[i]-x[j] if j>=0 else x[i])*2<=s)
def packed(x,features,degree):
    p=[atom(x,t) for t in features]
    if degree==2:p+=[int(a and b) for a,b in combinations(p,2)]
    return sum(a<<i for i,a in enumerate(p))
def decision(c,x):
    if c[0]==0:return atom(x,c[1:])
    _,s,a,b=c
    return (s>>(decision(a,x)+2*decision(b,x)))&1
def signed(spec,x):
    a=packed(x,spec["inputs"],spec["degree"])^spec["anchor"][0];v=spec["anchor"][1]
    for k,s,y in spec["rows"]:
        if a>>k&1:a^=s;v^=y
    return None if a else v
def applies(spec,x):
    if not spec:return False
    if spec["kind"]=="relative":return signed(spec,x)==2
    p=spec["expression"]
    return all((decision(c,x)^f)==p["branch"] for c,f in p["aliases"])

class CheckSystem:
    def __init__(self,features,degree):
        self.features=features;self.degree=degree
        self.first=None;self.rows={};self.bad=False
    def deviation(self,q):
        p=packed(q,self.features,self.degree)^self.first[0];y=self.first[1]
        while p and p.bit_length() in self.rows:
            a,b=self.rows[p.bit_length()];p^=a;y^=b
        return p,y
    def add(self,v):
        if self.bad:return
        if self.first is None:self.first=(packed(v["atoms"],self.features,self.degree),CODE[v["y"]]);return
        q,c=self.deviation(v["atoms"]);c^=CODE[v["y"]]
        if q:self.rows[q.bit_length()]=(q,c)
        elif c:self.bad=True
    def predict(self,x):
        if self.bad:return None
        a,b=self.deviation(x)
        return None if a else b
    def check(self,r,past):
        assert r["degree"]==self.degree and r["rank"]==len(self.rows)
        assert r["anchor"]==list(self.first)
        assert bool(r["contradiction"])==self.bad
        if self.bad:
            s,y=0,0
            for j in r["contradiction"]:
                q=past[j];s^=packed(q["atoms"],self.features,self.degree);y^=CODE[q["y"]]
            assert s==0 and y!=0

def histories(z,stats):
    f=z["features"];warm=z["past"];option={q["id"]:q for q in z["menu"]};roots=z.get("parents",{})
    for m,a in z["methods"].items():
        c=stats[m];past={v["id"]:v for v in warm}
        eq=[CheckSystem(f,i) for i in C["degree"]] if m!="growth" and f else []
        for v in warm:
            for b in eq:b.add(v)
        old_id=list(past);c.update(cases=1,pairs=len(a["journal"]))
        for b in eq:c["initial_exact_"+str(b.degree)]+=not b.bad
        for q in a["journal"]:
            v=q["fact"];key=q["ticket"]
            assert key==v["id"] and key not in past and option[key]["atoms"]==v["atoms"] and v["y"]==kind(v["delta"])
            assert q["expected"]==[b.predict(v["atoms"]) for b in eq]
            for b,r in zip(eq,q["before"],strict=True):b.check(r,past)
            p=q["comparison"]
            if p:
                before=past[p["ref"]]
                assert p["changed"]==[i for i,t in enumerate(f) if atom(v["atoms"],t)!=atom(before["atoms"],t)]
                assert p["relative_outcome"]==CODE[before["y"]]^CODE[v["y"]]
                same=key in roots and p["ref"] in roots and roots[key]==roots[p["ref"]]
                assert same==p["common_parent"]
                c.update(contrasts=1,one_test_change=int(len(p["changed"])==1),siblings=int(same),
                         siblings_reverse=int(same and p["relative_outcome"]==3))
            past[key]=v
            for b,r in zip(eq,q["after"],strict=True):b.add(v);b.check(r,past)
        for b,r in zip(eq,a["final_relations"],strict=True):b.check(r,past)
        if m=="relations_yoked":assert a["journal"] and [v["fact"] for v in a["journal"]]==[v["fact"] for v in z["methods"]["growth"]["journal"]]
        if m=="relations_active":
            same=[v["ticket"] for v in a["journal"]]==[v["ticket"] for v in z["methods"]["growth"]["journal"]]
            c.update(different_orders=int(not same))
        def clashes(encode):
            q=defaultdict(set)
            for v in past.values():q[encode(v["atoms"])].add(v["y"])
            return any(len(k)>1 for k in q.values())
        c.update(raw_observation_conflict=int(clashes(tuple)),
                 coded_conflict=int(clashes(lambda o:tuple(atom(o,t) for t in f))))
        d=a["proposal"];rel=d and d["kind"]=="relative";yes=z["kept"][m]
        c.update(proposed=int(d is not None),relative=int(bool(rel)),retained=int(yes),retained_relative=int(bool(rel and yes)))
        if rel:
            q=next(b for b in eq if not b.bad)
            assert d["degree"]==q.degree and len(d["rows"])==len(q.rows)
            for v in past.values():assert signed(d,v["atoms"])==CODE[v["y"]]
            c.update({f"rel_degree{q.degree}":1,f"complete_degree{q.degree}":int(len(q.rows)==len(f)+(len(f)*(len(f)-1)//2 if q.degree==2 else 0))})
            assert d["proof"] and all(past[j]["y"]==2 and j not in old_id for j in d["proof"])

def outcome(c,code,d,used):
    c.update({code+"_runs":1,code+"_uses":int(bool(used)),code+"_fix":int(kind(d)==2),code+"_harm":int(kind(d)==0)})

def actor(z,m):
    name=m.removesuffix("_kept")
    return z["methods"][name]["proposal"] if name in ARMS and (m==name or z["kept"][name]) else None

def trace(p,h):
    assert 0<len(p)<=h and not any(t[-1] or t[-2] for t in p[:-1])
    assert len(p)==h or p[-1][-1] or p[-1][-2]

def chase(z,by):
    n=Counter(cases=1,eligible=int(z["eligible"]))
    if not z["eligible"]:return n,None
    old=stored(V262/"chase_run1/data"/f'{z["archive"]}.json.gz')
    assert all(old[k]==z[k] for k in ("source","rep","scope","macro"))
    p=old["past"]+[dict(q["fact"],id="v262/"+q["ticket"]) for q in old["methods"]["literal_active"]["journal"]]
    assert p==z["past"]
    histories(z,by);n.update(past=len(p),choices=len(z["menu"]),prelude_steps=len(z["preludes"]))
    prefix={}
    for s in ("train_prefix","validate_prefix","held_prefix"):
        prefix[s]={str(q["id"]):q for q in z[s] if q["obs"] is not None}
        n[s]=len(z[s]);n[s+"_steps"]=sum(len(q["trace"]) for q in z[s])
    obs={}
    for e in z["preludes"]:
        b=prefix["train_prefix"][e["parent"]];walk=int(e["ticket"].split("/")[-1])
        assert e["step"][0]==walk and 0<=walk<8 and len(b["trace"])+1==e["at"]
        if e["eligible"]:
            assert e["obs"] and not e["step"][-1] and not e["step"][-2]
            o=e["obs"];assert [o["x"]]+[atom(o["atoms"],t) for t in z["rep"]]==z["scope"]
            obs[e["ticket"]]=(o,b["trace"]+[e["step"]],e["parent"],e["step"])
    assert z["parents"]=={k:a for k,(_,_,a,_) in obs.items()}
    assert z["menu"]==[dict(id=k,atoms=o["atoms"]) for k,(o,*_) in obs.items()]
    def pair(q,e,p):
        t=q["trace"];assert q["atoms"]==e["atoms"] and t["at"]==len(p) and t["script"]==z["macro"] and t["ctx"]==z["scope"]
        assert t["already"]==any(r[3]>0 for r in p) and str(t["id"])==q["id"]
        out=[]
        for r in ("A","Q"):
            qd=t[r];trace(qd,128-len(p));out.append([not qd[-1][-2],t["already"] or any(g[3] for g in qd)])
        assert q["delta"]==dlt(*out) and q["y"]==kind(q["delta"])
        assert q["physical"]==sum(len(t[r]) for r in ("A","Q"))
        return q["physical"]
    example=None
    for m in ARMS:
        receipts=z["actual"][m];j=z["methods"][m]["journal"]
        n[m+"_pairs"]=len(receipts);n[m+"_steps"]=sum(pair(v,*obs[v["id"]][:2]) for v in receipts)
        if m=="relations_yoked":assert not receipts;continue
        for t,r in zip(j,receipts,strict=True):
            assert t["fact"]=={k:r[k] for k in t["fact"]}
            c=t["comparison"]
            if example is None and c and c["common_parent"] and c["relative_outcome"]==3:
                ref=next(a for a in receipts if a["id"]==c["ref"])
                bs=obs[r["id"]];other=obs[ref["id"]];assert bs[2]==other[2]
                example=dict(seed=z["seed"],method=m,parent=bs[2],map=prefix["train_prefix"][bs[2]]["map"],
                  changed_tests=c["changed"],prelude_actions=[other[3][0],bs[3][0]],
                  actual_subjects=[ref,r])
    diffs=defaultdict(list);identical=Counter()
    for phase in ("validation","held"):
        for mode,entries in z[phase].items():
            for e in entries:
                a=e["results"]["A"];k=e.get("at",0);earlier=e.get("earlier",False)
                if mode=="focal":
                    sc="validate_prefix" if phase=="validation" else "held_prefix"
                    p=prefix[sc][e["ticket"]]["trace"];assert k==len(p) and earlier==any(v[3] for v in p)
                for name,r in e["results"].items():
                    b=r["trace"];trace(b,128-k);assert len(b)==r["steps"] and r["initial"]==a["initial"]
                    assert r["req"]==[not b[-1][-2],earlier or any(v[3] for v in b)]
                    program=actor(z,name);slots={}
                    for s in r["edits"]:
                        assert s["plan"]==z["macro"] and s["ctx"][:len(z["scope"])]==z["scope"]
                        assert applies(program,s["obs"]["atoms"])
                        slots.update({s["t"]+i:u for i,u in enumerate(s["plan"]) if s["t"]+i<len(b)})
                    assert slots=={i:t for i,t,_ in r["forced_slots"]}
                    assert all(b[i][0]==(base%8+t%8)%8+8*(t//8) for i,t,base in r["forced_slots"])
                    assert r["actor"]==z["actors"][name]
                    n.update({phase+"_"+mode+"_runs":1,phase+"_"+mode+"_steps":len(b)})
                    if name=="A":continue
                    dg=dlt(a["req"],r["req"])
                    if phase=="validation":diffs[name]+=dg
                    else:outcome(by[name.removesuffix("_kept")],mode+("_kept" if name.endswith("_kept") else "_proposed"),dg,r["edits"])
                if phase=="held":
                    b=e["results"]["growth_kept"]["trace"]
                    for m in ARMS[1:]:by[m][mode+"_identical_to_growth_kept"]+=e["results"][m+"_kept"]["trace"]==b
    for m in ARMS:assert z["kept"][m]==(actor(z,m) is not None and 1 in diffs[m] and -1 not in diffs[m])
    for q in z["single"]:
        v=q["receipt"];p=prefix["held_prefix"][v["id"]]
        n.update(held_pairs=1,held_pairs_steps=pair(v,p["obs"],p["trace"]))
        for m in ARMS:assert q["applies"][m]==applies(actor(z,m),v["atoms"])
    return n,example

def relay(z,by):
    seed=z["seed"];f=z["family"];s=z["layout"];seen=Counter(cases=1)
    g=C["relay"];dim=g["bits"];N=1<<dim
    seq=list(range(1,N-1));random.Random(seed^0xE2394).shuffle(seq)
    assert s["warm"]==[0,N-1,*seq[:g["warm"]-2]] and sum(list(s.values())[1:],[])==seq[g["warm"]-2:]
    a,b,c,e=random.Random(seed^0x285979).sample(range(dim),4)
    assert [a,b,c,e]==z["external"]["directions"]
    def bits(x):return [(x>>j)&1 for j in range(dim)]
    def raw(r,x,phase,move,u=None):
        if u is None:u=random.Random((seed<<17)^(phase<<7)^x).randrange(2)
        g=(seed+17*x+phase)%5;d=bits(x);p,q,t,v=[d[i] for i in (a,b,c,e)]
        if f=="ternary":shift=-1 if (p^q) and t else 0 if (not t) and v else 2
        else:shift=-{"single":p,"selector":q if p else t,"parity":p^q^t,"latent":p^u}[f]
        out=[]
        assert len(r)==3
        for scope,o in enumerate(r):
            result=g if scope==1 else (g+shift+move)%5
            assert o==[seen["invocations"],2*x+u,scope,g,result,0,move]
            out.append(result==g);seen.update(invocations=1,stages=1+(scope==0))
        return out
    def pair(proof,fact,x,phase,u=None):
        assert proof["x"]==x and proof["id"]==fact["id"] and proof["phase"]==phase and proof["u"]==u
        delta=dlt(*(raw(r,x,phase,m,u) for m,r in enumerate(proof["raw"])))
        assert fact["y"]==kind(delta) and fact["delta"]==delta and fact["atoms"]==bits(x)
    for i,(r,t,x) in enumerate(zip(z["past_raw"],z["past"],s["warm"],strict=True)):pair(r,t,x,21+i)
    assert z["menu"]==[dict(id=f"try/{x:03}",atoms=bits(x)) for x in s["practice"]]
    histories(z,by)
    for m in ARMS:
        receipts=z["actual"][m];j=z["methods"][m]["journal"]
        assert len(j)==C["relay"]["query"]
        if m=="relations_yoked":assert not receipts;continue
        for q,t in zip(j,receipts,strict=True):
            x=int(q["ticket"].split("/")[-1]);assert x in s["practice"]
            pair(t,q["fact"],x,51)
    vd=defaultdict(list)
    for phase,num in (("validation",71),("held",91)):
        col=z[phase];domain=[(x,u) for x in s[phase] for u in ((0,1) if f=="latent" and num==91 else (None,))]
        assert [(w["x"],w["u"]) for w in col]==domain
        for w in col:
            x=w["x"];u=w["u"]
            for m,r in w["results"].items():
                s0=actor(z,m);use=applies(s0,bits(x));st=raw(r,x,num,int(use),u)
                if m=="A":r0=st;continue
                d=dlt(r0,st)
                if num==71:vd[m]+=d
                else:outcome(by[m.removesuffix("_kept")],"kept" if m.endswith("_kept") else "proposed",d,use)
    for m in ARMS:assert z["kept"][m]==(actor(z,m) is not None and 1 in vd[m] and -1 not in vd[m])
    for p in z["marginal"]:
        r=p["proof"];v=p["fact"];x,u=r["x"],r["u"];pair(r,v,x,91,u)
        for m in ARMS:
            d=actor(z,m);s0=applies(d,bits(x));assert p["scope"][m]==s0
            if d and d["kind"]=="relative":
                guess=signed(d,bits(x))
                by[m].update(unknown=int(guess is None),contrary=int(guess is not None and guess!=CODE[v["y"]]))
    assert all(z["external"][k]==seen[k] for k in ("invocations","stages"))
    ex=None
    if f=="parity":
        u=actor(z,"relations_yoked");kept=z["kept"]["relations_yoked"]
        if u and u["kind"]=="relative" and kept:
            ex=dict(seed=seed,growth_kept=z["kept"]["growth"],coefficients=u,initial=bits(0),at_zero=signed(u,bits(0)),
                single_changes=[signed(u,bits(1<<i)) for i in range(dim)],environment_audit_directions=[a,b,c,e])
    return seen,ex

def main():
    a=HERE/"chase_run1";b=HERE/"relay_run1";nf=check_pins(a);nr=check_pins(b)
    v={m:Counter() for m in ARMS};u={k:{m:Counter() for m in ARMS} for k in C["relay"]["families"]}
    x,y=Counter(),Counter();show={};h=C["chase"];s=C["relay"]
    for i in range(h["n"]):
        seed=h["seed_start"]+i;case=stored(a/"data"/f"{seed}.json.gz");assert case["seed"]==seed
        d,e=chase(case,v);x.update(d)
        if e:show.setdefault("pursuit",e)
    seq=product(range(s["base_seeds"]),s["families"])
    with gzip.open(b/"cases.jsonl.gz","rt",encoding="utf8") as f:
        for line,(i,k) in zip(f,seq,strict=True):
            case=json.loads(line);assert (case["seed"],case["family"])==(s["seed_start"]+i,k)
            d,e=relay(case,u[k]);y.update(d)
            if e and not e["growth_kept"]:show.setdefault("parity",e)
    assert nf["counts"]==dict(x) and nr["counts"]==dict(y)
    assert sum(v for k,v in x.items() if k.endswith("_steps"))==nf["environment_steps"]
    out=HERE/"analysis1";out.mkdir()
    summary=dict(chase=dict(native=nf,by_arm=v),relay=dict(native=nr,by_family=u),optimizer_steps=0)
    for n,r in (("summary",summary),("examples",show)):
        with (out/(n+".json")).open("x",encoding="utf8") as f:json.dump(r,f,indent=2,allow_nan=False)
    print(json.dumps(dict(chase=x,relay=y,optimizer_steps=0),indent=2))
if __name__=="__main__":main()
