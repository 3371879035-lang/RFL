"""Read the saved trajectories, reconstruct choices, exposure and ridge solutions; no simulator rollouts."""
import csv,gzip,json
from collections import Counter,defaultdict
from dataclasses import asdict
import numpy as np
import run333 as q
from audit_296 import physical
from read332 import divergence,trapez,sha_state
from rfl_feedback_training_v331 import relation
O=q.O;A=q.A;G,PAIR,POOL,CTX=A;P="prior";AR=(*A,P)
def val(new,old):return 0 if old==new else -1 if old&~new else 1
def goal(c,k,z):
    c[k+"_n"]+=1;c[k+"_dual"]+=z==3;c[k+"_time"]+=bool(z&1);c[k+"_intact"]+=bool(z&2)
def change(c,k,y,z):
    c[k+"_"+relation(y,z)]+=1;c[k+"_direction"]+=val(y,z)
def pick(s):return 0 if max(s)<=1.e-12 else (1 if s[0]>=s[1] else 2)
def dmat(off,context):
    z=np.array(off["latent"]);b=np.array(off["old"]);act=np.eye(4)[off["actions"]]
    X=np.column_stack((np.eye(2),np.diag(b),act))
    if context:X=np.column_stack((X,np.tile(z,(2,1)),np.stack([np.kron(row,z) for row in act])))
    return X
def matched(c,d,chosen,candidates):
    y=0 if not chosen else d[chosen-1]
    potential=max([0,*d])
    c["offers"]+=1;c["useful_offers"]+=int(potential==1)
    c["acted"]+=bool(chosen);c["chose_first"]+=chosen==1;c["chose_other"]+=chosen==2
    c["captured"]+=y==1;c["spoiled"]+=y==-1;c["missed_held"]+=bool(potential and not chosen)
    c["missed_other"]+=bool(potential and chosen and y!=1);c["net"]+=y;c["regret"]+=potential-y
    if chosen:c["sum_predicted_edits"]+=candidates[chosen-1]
def writecsv(name,fields,rows):
    with (O/name).open("x",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f);w.writerow(fields);w.writerows(rows)

class Batch:
    def __init__(self,m):
        self.m=m;self.n=8+(160 if m!=POOL else 0);self.X=[];self.y=[];self.roots=0
    def add(self,x,b,js,ds):
        factor=len(js)**-.5
        self.X.extend(x[j]*factor for j in js);self.y.extend((d-b[j])*factor for j,d in zip(js,ds));self.roots+=1
    def solve(self):
        X=np.array(self.X).reshape(-1,self.n);y=np.array(self.y)
        Q=2*np.eye(self.n)+X.T@X;return np.linalg.solve(Q,X.T@y),Q

def one(i):
    with gzip.open(O/f"{i}.jsonl.gz","rt",encoding="utf8") as f:E=[json.loads(line) for line in f]
    assert all(e["seq"]==j for j,e in enumerate(E))
    origin=E[0];end=E[-1];assert origin["event"]=="origin" and end["event"]=="end" and end["life"]==i
    bank=origin["banks"];ex=q.v.ChangingArena(origin["seed"]);ex.set_world(origin["world"])
    for k,(off,n) in q.C["banks"].items():assert set(q.v.roots(ex,off,q.C["zones"],n))==set(bank[k])
    all_roots=sum(bank.values(),[]);assert len(set(all_roots))==len(all_roots)
    p={};offers={};ans={};learn={};select={};comm={};cp={}
    phases=defaultdict(Counter);bill=defaultdict(Counter)
    for e in E[1:]:
        ev=e["event"];r=e.get("root");m=e.get("arm")
        if ev=="path":
            ph=e["phase"];k=(ph,r,m,e["tag"],e["k"]);assert k not in p;p[k]=e
            physical(dict(trace=e["trace"],result=e["Z"]),asdict(ex.specs[r]))
            phases[ph].update(episodes=1,steps=len(e["trace"]))
            for v in e["charged"]:bill[v].update(episodes=1,steps=len(e["trace"]))
        elif ev=="offer":assert r not in offers;offers[r]=e
        elif ev=="outcomes":assert r not in ans;ans[r]=e
        elif ev=="online_commit":comm[r]=e
        elif ev=="learn":learn[r]=e
        elif ev=="select":select[m]=e
        elif ev=="checkpoint":cp[e["k"]]=e
    assert sum((w for w in phases.values()),Counter())==end["counts"]
    assert all(bill[m]==end["bill"][m] and bill[m]["episodes"]==144 for m in A)
    stats={m:Counter() for m in (*AR,"keep","incumbent")};op={m:Counter() for m in AR};direct=defaultdict(Counter)
    paid={m:Counter() for m in A};bs={m:Batch(m) for m in (PAIR,POOL,CTX)}
    equal={m:Counter() for m in (POOL,CTX)};rows=[];examples={};wit=Counter();mode_totals=Counter()
    def path(ph,r,m,tag,k=None):return p[ph,r,m,tag,k]
    def check_branch(r):
        e=ans[r];ph=e["phase"];k=e["k"];common=e["common"];s=e["side"]
        b=path(ph,r,"shared","base",k);f=path(ph,r,"shared","probe_first",k)
        o=path(ph,r,"shared","probe_other",k) if common else None
        assert f["seq"]<b["seq"]<e["seq"] and (not o or b["seq"]<o["seq"]<e["seq"])
        y={int(j):n for j,n in e["Ys"].items()};z=b["Z"];assert z==e["Z"]
        if r in offers:
            x=offers[r];assert x["phase"]==ph and x["seq"]<f["seq"] and x["first_executed"]==s
            t=x["t"];u=x["actions"];assert len({*u,x["b"]})==3 and x["visible"]==b["trace"][t]["at"]["x"]
            assert all(tt<t for tt in x["prior_ticks"])
            if x["mode"]=="positive":assert x["old"][0]>1.e-12
            else:assert len(x["prior_ticks"])==int(x["mode"][-1])
            assert x["choices"]=={m:pick(g) for m,g in x["scores"].items()}
            assert set(y)==({0,1} if common else {s})
            for j,tr in [(s,f)]+([(1-s,o)] if o else []):
                assert divergence(b,tr)==(t,x["b"],u[j]) and y[j]==tr["Z"]
        else:
            assert not y and divergence(b,f) is None and (not o or divergence(b,o) is None)
        return e,b,f,o,y
    order=sorted(learn,key=lambda r:learn[r]["k"])
    for r in order:
        e,b,f,o,y=check_branch(r);k=e["k"];s=e["side"];l=learn[r];z=b["Z"];common=r in bank["triple"]
        assert e["common"]==common and r in bank["triple"]+bank["pair_extra"]
        on=path("train",r,G,"own",k)
        assert on["seq"]<b["seq"] and e["seq"]<l["seq"]
        dv=divergence(b,on);assert bool(dv)==(r in comm)==bool(l["online_paid"])
        if dv:assert dv==(comm[r]["t"],comm[r]["b"],comm[r]["a"]) and comm[r]["seq"]<on["seq"]
        for tag,row in [("own",on),("base",b),("probe_first",f)]+([("probe_other",o)] if o else []):
            for m in row["charged"]:
                g=paid[m];goal(g,"training",row["Z"]);change(g,"training",row["Z"],z)
        assert (not l["readers"])==(r not in offers)
        if r in offers:
            assert set(l["readers"])==({PAIR,POOL,CTX} if common else {PAIR})
            x=offers[r]
            for m,change_ in l["readers"].items():
                idx=change_["idx"];assert idx==([s] if m==PAIR else [0,1])
                assert change_["labels"]==[val(y[j],z) for j in idx]
                assert np.allclose(change_["before"],x["scores"][m],atol=1.e-10)
                bs[m].add(dmat(x,m!=POOL),x["old"],idx,change_["labels"])
        if l["witness"] is not None:
            w=l["witness"];before=path("witness",w,CTX,"before",k);after=path("witness",w,CTX,"after",k)
            assert e["seq"]<before["seq"]<after["seq"]<l["seq"]
            d=divergence(before,after);rel=relation(after["Z"],before["Z"])
            wit["scheduled"]+=1;wit["real_update"]+=bool(y);wit["action_changed"]+=bool(d)
            if not y:assert not d
            if d:
                wit[rel]+=1
                oldv=l["readers"][CTX]["before"];newv=l["readers"][CTX]["after"]
                examples.setdefault("witness_"+rel,dict(life=i,source=r,witness=w,reference=z,
                    alternatives=y,old_scores=oldv,new_scores=newv,action_transition=d,old_goals=before["Z"],new_goals=after["Z"]))
    final_w={}
    for m,a in bs.items():
        w,Q=a.solve()
        with np.load(O/f"{i}_{m}.npz") as saved:
            final_w[m]=saved["w"]
            assert np.max(np.abs(w-final_w[m]))<1.e-8
            assert np.max(np.abs(Q@saved["P"]-np.eye(a.n)))<1.e-8
        assert end["readers"][m]=={"roots":a.roots,"answers":len(a.y)}
        paid[m].update(update_roots=a.roots,answers=len(a.y))
    assert sha_state(O/f"{i}_online.pt")==end["online_end"]
    assert sum(l["online_paid"]+l["online_natural"] for l in learn.values())==end["online_steps"]
    paid[G]["answers"]=sum(l["online_paid"] for l in learn.values());paid[G]["update_roots"]=paid[G]["answers"]
    cb=end["previous"]=="draft"
    def inc(ph,r):
        if ph=="panel":return path(ph,r,P,"prior") if cb else path(ph,r,"shared","base")
        return path(ph,r,P,"policy") if cb else path(ph,r,"shared","base")
    for m in A:
        curr=[inc("panel",r) for r in bank["panel"]];draft=[path("panel",r,m,"draft") for r in bank["panel"]]
        zs=[a["Z"] for a in curr];ys=[a["Z"] for a in draft];se=select[m]
        assert se["decision"]["profiles"]==dict(current=zs,draft=ys)
        assert max(a["seq"] for a in curr+draft)<se["seq"]
        adopted=all(y&z==z for y,z in zip(ys,zs)) and zs!=ys
        assert adopted==(se["decision"]["role"]=="draft")==(end["kept"][m]=="draft");stats[m]["adopted"]=int(adopted)
    pairs=[(CTX,POOL),(CTX,PAIR),(CTX,G),(CTX,P),(PAIR,G),(POOL,G)]
    for r in bank["held"]:
        e,b,_,_,y=check_branch(r);base=b["Z"];incrow=inc("held",r)
        goal(stats["keep"],"natural",base);goal(stats["incumbent"],"natural",incrow["Z"])
        if y:
            x=offers[r];ds=[val(y[j],base) for j in range(2)]
            mode_totals["eligible"]+=1;mode_totals["possible"]+=max(0,*ds)
            mode_totals["possible_only_second"]+=ds[1]==1 and ds[0]!=1
            mode_totals["different_directions"]+=ds[0]!=ds[1]
            rows.append(dict(root=r,ds=ds,choices=x["choices"],scores=x["scores"],Z=base,Y=y,t=x["t"],actions=x["actions"]))
            for m in AR:
                s=x["scores"][m];j=pick(s);matched(op[m],ds,j,s)
                if m!=G and m!=P:
                    xv=dmat(x,m!=POOL)@final_w[m]+x["old"]
                    assert np.allclose(np.clip(xv,-1.,1.),s)
            if x["choices"][POOL]!=x["choices"][CTX]:
                dc=lambda m:([0]+ds)[x["choices"][m]]
                delta=dc(CTX)-dc(POOL)
                if delta:
                    key="ctx_better" if delta>0 else "ctx_worse"
                    examples.setdefault(key,dict(life=i,root=r,t=x["t"],base=base,actions=x["actions"],Ys=y,
                       pool=x["choices"][POOL],context=x["choices"][CTX],pool_scores=x["scores"][POOL],context_scores=x["scores"][CTX]))
        z={}
        for m in AR:
            a=path("held",r,m,"policy");z[m]=a["Z"];d=divergence(b,a);c=stats[m]
            goal(c,"natural",a["Z"]);change(c,"vs_keep",a["Z"],base);change(c,"vs_installed",a["Z"],incrow["Z"])
            c["natural_acted"]+=bool(d)
            if m in A:
                applied=path("held",r,m,"installed");chosen=a if end["kept"][m]=="draft" else incrow
                assert divergence(applied,chosen) is None and select[m]["seq"]<e["seq"]<a["seq"]
                goal(c,"installed",applied["Z"]);change(c,"installed_vs_inc",applied["Z"],incrow["Z"])
        for l,h in pairs:
            d=direct[l+"__"+h];change(d,"natural",z[l],z[h]);d["delta_dual"]+=int(z[l]==3)-int(z[h]==3)
    n=min(op[POOL]["acted"],op[CTX]["acted"])
    for m in (POOL,CTX):
        ordered=sorted(rows,key=lambda r:(-max(r["scores"][m]),r["root"]))
        for ix,row in enumerate(ordered):
            s=row["scores"][m];choice=(1 if s[0]>=s[1] else 2) if ix<n else 0
            matched(equal[m],row["ds"],choice,s)
        assert equal[m]["acted"]==n
    curves={m:{} for m in A}
    for k in q.C["checkpoints"]:
        for m in A:
            counts=Counter()
            for r in bank["curve"]:
                p0=path("curve",r,"shared","base",0)
                px=path("curve",r,P,"policy",0) if not k else path("curve",r,m,"policy",k)
                goal(counts,"natural",px["Z"]);change(counts,"vs_keep",px["Z"],p0["Z"])
            counts.update(cp[k]["bills"][m]);curves[m][k]=counts
    auc={}
    t=min(curves[m][8]["steps"] for m in A)
    for m in A:
        vs=list(curves[m].values());yc=[d["natural_dual"]/d["natural_n"] for d in vs]
        auc[m]=trapez([d["steps"] for d in vs],yc,t)
    for m in A:paid[m].update(bill[m])
    return dict(life=i,seed=origin["seed"],incumbent=end["previous"],counts=end["counts"],phases=phases,
                paid=paid,natural=stats,opportunity=op,coverage_matched=equal,direct=direct,curves=curves,auc=auc,
                basis=mode_totals,witness=wit,examples=examples)

def aggregate_signed(lives,field):
    out=defaultdict(Counter)
    for row in lives:
        for m,z in row[field].items():out[m].update(z)
    return out
def main():
    close=q.read(O/"exit.json");assert close["complete"] and close["lives"]==list(range(8))
    assert all(q.v.digest(q.REPO/p)==sha for p,sha in q.read(O/"start.json")["inputs"].items())
    lives=[one(i) for i in close["lives"]]
    fields=("paid","phases","natural","opportunity","coverage_matched","direct")
    agg={f:aggregate_signed(lives,f) for f in fields}
    agg["counts"]=dict(sum((Counter(v["counts"]) for v in lives),Counter()))
    assert agg["counts"]==close["counts"]
    for f in ("basis","witness"):
        agg[f]=Counter()
        for v in lives:agg[f].update(v[f])
    curves={m:{k:Counter() for k in q.C["checkpoints"]} for m in A}
    for life in lives:
        for m in A:
            for k,x in life["curves"][m].items():curves[m][k].update(x)
    agg["curves"]=curves;agg["mean_equal_step_auc"]={m:sum(u["auc"][m] for u in lives)/len(lives) for m in A}
    agg["by_life_deltas"]={n:[u["direct"][n]["delta_dual"] for u in lives] for n in agg["direct"]}
    examples={}
    for z in lives:
        for k,e in z["examples"].items():examples.setdefault(k,e)
    q.save(O/"analysis.json",agg);q.save(O/"by_life.json",lives);q.save(O/"examples.json",examples)
    keys=("train_episodes","train_steps","real_feedback_roots","alternative_answers","trial_loss","trial_trade","trial_gain",
          "held_both","held_deadline","held_integrity","natural_edits","adopted","installed_both",
          "controlled_offers","available_gain","acted","captured","spoiled","miss_hold","miss_other","net","regret")
    rows=[]
    for label,result in [("all",agg)]+[(u["life"],u) for u in lives]:
        for m in (*AR,"keep","incumbent"):
            n=result["natural"][m];tr=result["paid"].get(m,{});op=result["opportunity"].get(m,{})
            rows.append([label,m,*[tr.get(k,0) if m in A else None for k in ("episodes","steps","update_roots","answers","training_loss","training_trade","training_gain")],
                         *[n.get(k,0) for k in ("natural_dual","natural_time","natural_intact")],
                         n.get("natural_acted",0) if m in AR else None,
                         n.get("adopted",0) if m in A else None,n.get("installed_dual",0) if m in A else None,
                         *[op.get(k,0) if m in AR else None for k in ("offers","useful_offers","acted","captured","spoiled","missed_held","missed_other","net","regret")]])
    writecsv("results.csv",["life","arm",*keys],rows)
    writecsv("curves.csv",["life","arm","training_block","training_rollouts","training_steps","heldout_checks","dual","net_vs_keep"],
             ([label,m,k,c["episodes"],c["steps"],c["natural_n"],c["natural_dual"],c["vs_keep_direction"]]
              for label,cur in [("all",curves)]+[(u["life"],u["curves"]) for u in lives]
              for m in A for k,c in cur[m].items()))
    print("analyzed",agg["counts"],"eligible",dict(agg["basis"]))
    for m in AR:print(m,agg["natural"][m]["natural_dual"],{k:agg["opportunity"][m][k] for k in ("acted","captured","spoiled","regret")})
if __name__=="__main__":main()
