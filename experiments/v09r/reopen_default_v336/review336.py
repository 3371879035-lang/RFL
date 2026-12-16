"""Independent stored-path accounting and normal-equation replay. No simulator or learner imports."""
import csv,gzip,json,hashlib
from pathlib import Path
from collections import Counter,defaultdict
from itertools import combinations
from random import Random
import math
import numpy as np
HERE=Path(__file__).resolve().parent;R=HERE/"run1";REPO=HERE.parents[2];P=HERE.parent/"paired_timing_v334"/"run1"
def rd(p):return json.loads(p.read_bytes())
def events(p):
    with gzip.open(p,"rt",encoding="utf8") as f:yield from map(json.loads,f)
def save(p,x):
    with p.open("x",encoding="utf8") as f:json.dump(x,f,ensure_ascii=False,allow_nan=False,indent=2)
C=rd(HERE/"contract.json");A=("uniform","active");POL=tuple(m for m in C["arms"] if m not in ("online","base","incumbent"))
seqpairs=((1,0),(2,0),(2,1));pairs=list(combinations(range(4),2))
def rel(a,b):
    if a==b:return 0
    if a&b==b:return 1
    if a&b==a:return -1
    return 0
def mask(trace):
    z=int(not any(q["missed"] for q in trace) and not any(trace[-1]["remaining"]))
    return z+2*int(not any(q["damaged"] for q in trace))
def input_at(tr,t):
    now=tr[t]["at"]["x"];last=tr[t-1];prev=last["at"]["x"]
    prev_action=last["at"]["action"]
    prev_resp=[last["made"],last["heat"]-prev[1],int(last["damaged"]),int(last["missed"])]
    return [*now[:8],int(bool(now[-1]&1)),int(bool(now[-1]&2)),*(a-b for a,b in zip(now[1:8],prev[1:8])),*(int(j==prev_action) for j in range(4)),*prev_resp]
def prefix(k,o,t,a):
    kt,ot=k["trace"],o["trace"]
    assert kt[:t]==ot[:t] and kt[t]["at"]["x"]==ot[t]["at"]["x"] and kt[t]["at"]["action"]!=a==ot[t]["at"]["action"]
def historic():
    out=[]
    for i in C["sources"]:
        base={};fixed={};n=0
        for q in events(P/f"{i}.jsonl.gz"):
            if q["event"]=="checkpoint" and q["k"]==96:break
            if q.get("phase")!="train":continue
            r=q["root"]
            if q["event"]=="path":
                a=q["tag"]
                if a=="base":base[r]=q
                elif a.startswith("fixed_"):fixed[r,int(a[6:])]=q
            if q["event"]!="book":continue
            t=q["old_t"];o=q["A"];b=q["old_base"];n+=1
            if t is None or o==b:continue
            krec,orec=base[r],fixed[r,t]
            prefix(krec,orec,t,o)
            assert krec["trace"][t]["at"]["action"]==b and mask(krec["trace"])==q["Z"] and mask(orec["trace"])==q["old_y"]
            out.append(dict(i=i,r=r,t=t,x=input_at(krec["trace"],t),o=o,b=b,K=q["Z"],O=q["old_y"]))
        assert n==96
    assert out==rd(R/"historic_pairs.json");return out

def oriented(a,b):
    f=np.zeros(10);f[a]=1;f[b]=-1;f[4+pairs.index(tuple(sorted((a,b))))]=1 if a>b else -1;return f
class Equations:
    def __init__(self,hist,i,ck,flat=False):
        self.ck,self.flat=ck,flat
        wt=np.array([1. if q["i"]==i else 1/7 for q in hist]);X=np.array([q["x"] for q in hist])
        if not flat:
            mu=np.average(X,axis=0,weights=wt);sd=np.sqrt(np.average((X-mu)**2,axis=0,weights=wt))
            assert np.allclose(mu,ck["center"]) and np.allclose(np.where(sd>1.e-10,sd,1.),ck["scale"])
        H=np.array([self.row(q["x"],q["o"],q["b"]) for q in hist]);y=np.array([rel(q["O"],q["K"]) for q in hist])
        self.G=np.eye(H.shape[1])+(H.T*wt)@H;self.b=H.T@(wt*y);self.refresh()
        lever=np.sum((H@self.inv)*H,axis=1)*wt;self.noise=np.average(((y-H@self.w)/(1-lever))**2,weights=wt)
    def row(self,x,a,b):
        orientation=oriented(a,b)
        if self.flat:return orientation
        z=np.tanh((np.asarray(x)-self.ck["center"])/self.ck["scale"])
        radial=np.exp(-np.square(z-self.ck["nodes"]).mean(axis=1)/(2*self.ck["width"]))
        return np.kron(orientation,np.r_[1.,z/math.sqrt(len(z)),radial/math.sqrt(len(radial))])
    def H(self,x,acts):return np.array([self.row(x,acts[a],acts[b]) for a,b in seqpairs])
    def refresh(self):
        self.inv=np.linalg.inv(self.G);self.w=np.linalg.solve(self.G,self.b)
    def update(self,items):
        for q,end in items:
            h=self.H(q["x"],q["actions"]);y=[rel(end[a],end[b]) for a,b in seqpairs]
            self.G+=h.T@h/3;self.b+=h.T@y/3
        self.refresh()
    def info(self,q):
        h=self.H(q["x"],q["actions"]);V=h@self.inv@h.T
        p=V[:,0];s=math.sqrt(max(0.,self.noise*(p@np.linalg.solve(3*np.eye(3)+V,p))))
        u=abs(float(h[0]@self.w));return 0. if not s else (s*math.exp(-.5*(u/s)**2)/math.sqrt(2*math.pi)-u*math.erfc(u/s/math.sqrt(2))/2)/2
    def choice(self,q,binary):
        d=self.H(q["x"],q["actions"])@self.w;a,b,c=d
        if binary:arm=int(a>=0)
        else:arm=max((1,0,2),key=lambda j:(-a-b,a-c,b+c)[j]); 
        return arm,d
def stat(row,z):
    row.update(n=1,both=int(z==3),timely=int(z&1),intact=z>>1)
def change(c,old,new):
    c.update(n=1,strict_gain=int(rel(new,old)>0),strict_loss=int(rel(new,old)<0),trade=int(rel(new,old)==0 and new!=old),
             same=int(new==old),both_gained=int(old!=3 and new==3),both_lost=int(old==3 and new!=3))
def role_features(H):
    x,y,z=H
    return np.array([-x-y,x-z,y+z])/2
def life(i,hist):
    ck=dict(np.load(R/f"{i}_head.npz").items())
    models={m:Equations(hist,i,ck,m=="flat") for m in ("archive","uniform","active","flat")}
    path={};dec={};seq=-1;requests={};answers={};ret={};completed={m:[] for m in A}
    bill={m:Counter() for m in (*A,"online")};count=Counter();stages=defaultdict(Counter)
    curve=defaultdict(lambda:defaultdict(Counter));charges={m:Counter() for m in A};n_dec=n_scores=0
    for q in events(R/f"{i}.jsonl.gz"):
        seq+=1;assert q["seq"]==seq
        ev,r,k,m,ph,tag=q["event"],q.get("root"),q.get("k"),q.get("arm"),q.get("phase"),q.get("tag");key=(ph,k,m,tag,r)
        if ev=="origin":
            org=q;assert np.isclose(q["sigma2"],models["active"].noise)
        elif ev=="path":
            tr=q["trace"];n=len(tr);assert key not in path and 0<n<=14 and mask(tr)==q["Z"]
            assert all(t0==s["at"]["t"] for t0,s in enumerate(tr))
            path[key]=q;count.update(episodes=1,steps=n);stages[ph].update(episodes=1,steps=n)
            for arm in q["charged"]:bill[arm].update(episodes=1,steps=n)
            if ph=="curve":stat(curve[k][m],q["Z"])
        elif ev=="choice":
            assert key in path and key not in dec;dec[key]=q;s=q["site"]
            if s is None:continue
            t=s["t"];b,o,alt=s["actions"];assert len({b,o,alt})==3
            assert q["old_pick"]==[t,o,"old"] and (s["early_wait"]==(q["early"] is not None))
            if s["early_wait"]:assert q["early"][1]==1 and q["early"][0]<t
            assert input_at(path[key]["trace"],t)==s["x"] and path[key]["trace"][t]["at"]["action"]==[b,o,alt][s["d"]]
            candidates={int(a):v for a,v in s["alternative_scores"].items()}
            assert set(candidates)==set(range(4))-{b,o} and alt==max(candidates,key=lambda a:(candidates[a],-a))
            if m in ("archive","uniform","active","flat","binary"):
                model=models["active" if m=="binary" else m];d,sc=model.choice(s,m=="binary")
                assert d==s["d"] and np.allclose(sc,s["scores"],atol=2.e-9);n_dec+=1
        elif ev=="request":
            assert not any(("practice",k,"shared","K",r0) in path for r0 in q["roots"])
            order=[r0 for r0 in q["roots"] if str(r0) in q["sites"]];Random(org["seed"]*409+k).shuffle(order)
            assert q["order"]==order and all(z["steps_so_far"]==z["site"]["t"] for z in q["sites"].values())
            n=min(C["questions_per_batch"],len(order));assert q["bought"]["uniform"]==order[:n]
            vs={}
            for rr in order:
                val=models["active"].info(q["sites"][str(rr)]["site"]);assert abs(val-q["values"][str(rr)])<2.e-9;vs[rr]=q["values"][str(rr)];n_scores+=1
            assert q["bought"]["active"]==sorted(order,key=lambda r:-vs[r])[:n]
            requests[k]=q
        elif ev=="answer":
            req=requests[k];s=req["sites"][str(r)]["site"];t=s["t"]
            K=path["practice",k,"shared","K",r];O=path["practice",k,"closed","policy",r];N=path["practice",k,"alt","policy",r]
            assert K["seq"]>req["seq"] and min(O["seq"],N["seq"])>K["seq"] and q["KON"]==[p["Z"] for p in (K,O,N)]
            assert q["buyers"]==O["charged"]==N["charged"]==[m for m in A if r in req["bought"][m]]
            assert s["x"]==input_at(K["trace"],t) and s["actions"]==q["actions"]
            for j,m0 in enumerate(("closed","alt"),1):
                st=dec["practice",k,m0,"policy",r]["site"];assert (st["t"],st["actions"],st["x"])==(s["t"],s["actions"],s["x"])
                prefix(K,(O,N)[j-1],t,s["actions"][j])
            answers[r]=q["KON"]
            for m in q["buyers"]:
                e=q["KON"];c=charges[m];c.update(questions=1,old_useful=int(rel(e[1],e[0])>0),old_harmful=int(rel(e[1],e[0])<0),distinct=int(len(set(e))>1))
                c["would_not_use_old"]+=int(models[m].choice(s,False)[0]!=1)
        elif ev=="update":
            req=requests[k]
            for m in A:
                rr=[j for j in req["roots"] if j in req["bought"][m]]
                items=[(req["sites"][str(j)]["site"],answers[j]) for j in rr]
                models[m].update(items);completed[m]+=list(zip(rr,items))
                if m=="active":models["flat"].update(items)
            assert bill==q["bill"] and len({b["episodes"] for b in bill.values()})==1
            assert q["purchased"]==dict(archive=0,active=len(completed["active"]),uniform=len(completed["uniform"]),flat=len(completed["active"]))
        elif ev=="retain":ret[m]=q["verdict"]
    close=rd(R/f"{i}.json");assert close["counts"]==count and close["bill"]==bill
    assert all(np.allclose(v.w,ck[m],atol=1.e-8) for m,v in models.items())
    banks=org["banks"];assert len(set(sum(banks.values(),[])))==sum(len(b) for b in banks.values())
    table=defaultdict(Counter);installed=defaultdict(Counter);bc=defaultdict(Counter);profiles=defaultdict(Counter);per=defaultdict(Counter);groups=defaultdict(list);compare=defaultdict(Counter)
    cases=[];examples={};where=defaultdict(Counter);coverage=Counter();am=Counter()
    def get(r,m,ph="held",tag="policy"):return path[ph,None,m,tag,r]
    for m in C["retention"]:
        z=[get(r,"incumbent","panel")["Z"] for r in banks["panel"]];y=[get(r,m,"panel")["Z"] for r in banks["panel"]]
        assert ret[m]["profiles"]==dict(current=z,draft=y) and ret[m]["role"]==("draft" if z!=y and all(not b&~a for a,b in zip(y,z)) else "current")==close["kept"][m]
    comps=(("closed","active"),("closed","binary"),("veto","binary"),("veto","active"),("archive","active"),("flat","active"),("uniform","active"),("binary","active"),("incumbent","active"),("base","active"),("archive","uniform"))
    for r in banks["held"]:
        runs={m:get(r,m) for m in C["arms"]};Z={m:q["Z"] for m,q in runs.items()};sites={m:dec["held",None,m,"policy",r] for m in POL}
        s=sites["closed"]["site"];K,O,N=(Z[m] for m in ("veto","closed","alt"));mode=org["modes"][str(r)]
        for m,z in Z.items():stat(table[m],z)
        for j,m in comps:change(compare[j+"->"+m],Z[j],Z[m])
        for m in ret:
            selected=get(r,m,tag="installed");assert selected["trace"]==runs[m if ret[m]["role"]=="draft" else "incumbent"]["trace"];stat(installed[m],selected["Z"])
        typ="none" if s is None else ("after_wait" if s["early_wait"] else "without_early")
        cov=where[typ];cov.update(n=1,original=int(Z["base"]==3),incumbent=int(Z["incumbent"]==3),closed=int(O==3),veto=int(K==3),
                                 binary_ceiling=int(3 in (K,O)),triple_ceiling=int(3 in (K,O,N)),actual=int(Z["active"]==3))
        if s is None:
            assert all(z["site"] is None and runs[m]["trace"]==runs["closed"]["trace"] for m,z in sites.items());continue
        t=s["t"];b,o,n=s["actions"]
        for j,m in enumerate(("closed","alt"),1):prefix(runs["veto"],runs[m],t,(b,o,n)[j])
        for m,d in sites.items():
            h=d["site"];ch=h["d"];sel=(K,O,N)[ch]
            assert h["t"]==t and h["x"]==s["x"] and h["actions"]==s["actions"] and h["early_wait"]==s["early_wait"] and d["early"]==sites["closed"]["early"]
            assert runs[m]["trace"]==runs[("veto","closed","alt")[ch]]["trace"]
            good,bad=rel(O,K)>0,rel(O,K)<0;trade=rel(O,K)==0 and O!=K
            v=profiles[m];v.update(eligible=1,old_good=int(good),old_bad=int(bad),old_trade=int(trade),old_equal=int(O==K),
                honor_good=int(good and ch==1),veto_good=int(good and ch!=1),spoil_good=int(good and bool(O&~sel)),
                preserve_good=int(good and not O&~sel),intercept_bad=int(bad and ch!=1),restore_bad=int(bad and not K&~sel),
                bad_still_costs=int(bad and bool(K&~sel)),chosen_loses_K=int(bool(K&~sel)),
                alt_strict_best=int(rel(N,K)>0 and rel(N,O)>0),capture_alt_strict_best=int(ch==2 and rel(N,K)>0 and rel(N,O)>0),both=int(sel==3))
            v["KON"[ch]]+=1
            groups[m,mode,b,o].append((K,O,N,ch))
        before=sites["archive"]["site"];after=sites["active"]["site"]
        if before["d"]!=after["d"]:
            compare["archive->active"]["changed"]+=1
            change(am,Z["archive"],Z["active"])
            goodK=rel(O,K)
            outcome="help" if rel(Z["active"],Z["archive"])>0 else "hurt" if rel(Z["active"],Z["archive"])<0 else "trade" if Z["archive"]!=Z["active"] else "unchanged"
            if outcome not in examples and outcome!="unchanged":
                model=models["active"];H=model.H(s["x"],s["actions"]);roles=role_features(H);direction=roles[after["d"]]-roles[before["d"]]
                W0=models["archive"].w;allcs=[]
                for r0,(site,ys) in completed["active"]:
                    h=model.H(site["x"],site["actions"]);labels=[rel(ys[u],ys[v]) for u,v in seqpairs]
                    factor=float(direction@model.inv@h.T@(np.array(labels)-h@W0)/3)
                    allcs.append(dict(root=r0,t=site["t"],actions=site["actions"],KON=ys,contribution=factor))
                am0=float(direction@W0);am1=float(direction@model.w)
                assert abs(am0+sum(z["contribution"] for z in allcs)-am1)<1.e-8
                examples[outcome]=dict(source=i,world=org["world"],root=r,t=t,visible=s["visible"],actions=s["actions"],KON=[K,O,N],
                    before="KON"[before["d"]],after="KON"[after["d"]],previous_result=Z["archive"],actual_result=Z["active"],old_margin=am0,new_margin=am1,
                    strongest=sorted(allcs,key=lambda q:-abs(q["contribution"]))[:2])
        cases.append(dict(source=i,root=r,clock=mode,site=typ,t=t,K_action=b,O_action=o,N_action=n,K=K,O=O,N=N,
                          **{m:"KON"[q["site"]["d"]] for m,q in sites.items()}))
    for (m,mode,b,o),vals in groups.items():
        x=np.asarray(vals);rates=np.bincount(x[:,3],minlength=3)/len(x)
        for k0,o0,n0,_ in vals:
            options=(int(k0),int(o0),int(n0));k0=int(k0);o0=int(o0);rr=rel(o0,k0)
            z=bc[m];z["both"]+=sum((y==3)*v for y,v in zip(options,rates))
            if rr>0:
                z["honor_good"]+=rates[1];z["spoil_good"]+=sum(bool(o0&~y)*v for y,v in zip(options,rates))
            if rr<0:
                z["intercept_bad"]+=1-rates[1];z["restore_bad"]+=sum((not k0&~y)*v for y,v in zip(options,rates))
    overlap=len({r for r,_ in completed["active"]}&{r for r,_ in completed["uniform"]})
    return dict(source=i,world=org["world"],actual_line=org["line"],counts=count,stages=stages,bill=bill,held=table,installed=installed,
                profiles=profiles,same_frequency=bc,paired=compare,changed_cases=am,training=charges,overlap=overlap,
                n_requests=n_scores,n_forecasts=n_dec,coverage=where,curve=curve,kept=close["kept"],examples=examples),cases
def main():
    end=rd(R/"exit.json");assert end["complete"]
    for p,h in rd(R/"start.json")["inputs"].items():
        with (REPO/p).open("rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()==h
    hist=historic();rows=[];cases=[]
    for i in C["sources"]:
        q,subset=life(i,hist);rows.append(q);cases+=subset
    summary={}
    for f in ("stages","held","installed","profiles","same_frequency","paired","training","coverage","bill"):
        acc=defaultdict(Counter)
        for q in rows:
            for key,c in q[f].items():acc[key].update(c)
        summary[f]=acc
    for f in ("counts","changed_cases"):
        acc=Counter()
        for q in rows:acc.update(q[f])
        summary[f]=acc
    for f in ("overlap","n_requests","n_forecasts"):summary[f]=sum(q[f] for q in rows)
    summary["archive_pairs"]=len(hist);summary["curve"]={k:{m:sum(q["curve"][k][m]["both"] for q in rows) for m in ("active","binary","uniform","online")} for k in C["checks"]}
    summary["kept"]={m:[q["source"] for q in rows if q["kept"][m]=="draft"] for m in C["retention"]}
    assert summary["counts"]==end["counts"] and len(cases)==summary["profiles"]["active"]["eligible"] and summary["held"]["active"]["n"]==1536
    save(R/"results.json",dict(summary=summary,lives=rows))
    with (R/"sites.csv").open("x",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(cases[0]));w.writeheader();w.writerows(cases)
    with (R/"comparison.csv").open("x",encoding="utf-8-sig",newline="") as f:
        cols="strategy tasks both timely intact opened K O N saved_old_harm spoiled_old_good retained_both".split()
        w=csv.DictWriter(f,fieldnames=cols);w.writeheader()
        for m in C["arms"]:
            c=summary["held"][m];d=summary["profiles"].get(m,{});k=summary["installed"].get(m,{})
            w.writerow(dict(strategy=m,tasks=c["n"],both=c["both"],timely=c["timely"],intact=c["intact"],opened=d.get("eligible"),K=d.get("K"),O=d.get("O"),N=d.get("N"),
                            saved_old_harm=d.get("restore_bad"),spoiled_old_good=d.get("spoil_good"),retained_both=k.get("both")))
    print(json.dumps(dict(counts=summary["counts"],eligible=len(cases),held=summary["held"],adopted=summary["kept"])))
if __name__=="__main__":main()
