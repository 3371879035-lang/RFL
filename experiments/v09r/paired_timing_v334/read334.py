"""Stored-only reconstruction of all branches, costs, stopping distributions and retained whole policies."""
import csv,gzip,json,math,hashlib
from pathlib import Path
from collections import Counter,defaultdict
from dataclasses import asdict
from random import Random
import numpy as np
import run334 as s
from read333 import physical,divergence,trapez,sha_state
from rfl_feedback_training_v331 import relation
O=s.O;A=s.A;T=s.T;C=s.C;CT=s.CTX;CK=s.CLOCK;G=s.G
NAMES=(*T,G,"incumbent","base")
def gain(y,z):return 0 if y==z else -1 if z&~y else 1
def addpair(c,n,y,z,w=1):
    c[n+"_"+relation(y,z)]+=w;c[n+"_net"]+=w*gain(y,z);c[n+"_dual_diff"]+=w*(int(y==3)-int(z==3))
def goals(c,z):
    c["n"]+=1;c["both"]+=z==3;c["deadline"]+=bool(z&1);c["intact"]+=bool(z&2)
def dist(X,w):
    if len(X)==0:return np.empty(0),1.,np.empty(0)
    logits=X[:,:len(w)]@w;q=1./(1.+np.exp(-logits))
    s0=np.cumprod(np.r_[1.,1.-q])
    return (s0[:-1]*q),float(s0[-1]),q
def sum_signed(counters):
    c=Counter()
    for val in counters:c.update(val)
    return c
def wsha(path):
    return s.v.digest(path)
def opts_and_grad(rows,w):
    total=-.5*(w@w);grad=-w.copy()
    for row,X,ys in rows:
        old=gain(row["old_y"],row["Z"]);d=[gain(y,row["Z"]) for y in ys]
        p,po,q=dist(X,w);total+=po*old+np.dot(p,d)
        v=float(old)
        for j in range(len(d)-1,-1,-1):
            grad+=p[j]*(1.-q[j])*(d[j]-v)*X[j,:len(w)]
            v=q[j]*d[j]+(1.-q[j])*v
    return float(total),float(np.linalg.norm(grad))
def evlist(path):
    with gzip.open(path,"rt",encoding="utf8") as f:return [json.loads(t) for t in f]
def life(i):
    E=evlist(O/f"{i}.jsonl.gz");assert all(j==e["seq"] for j,e in enumerate(E))
    org,end=E[0],E[-1];assert org["event"]=="origin" and end["event"]=="end" and org["i"]==end["i"]==i
    arena=s.v.ChangingArena(org["seed"]);arena.set_world(org["world"])
    bs=s.genbanks(arena);assert bs==org["banks"]
    parent=s.read(s.P333/"run1"/f"{i}.json")
    inherited="v333_context" if parent["kept"]["triad_context"]=="draft" else "v332_live_all" if parent["previous"]=="draft" else "v329_original"
    assert org["inc"]==inherited and org["online"]==parent["online_end"] and org["prior"]==parent["ref_sha"]
    P={};picks={};B={};offers=defaultdict(list);old_slot={};binds={};select={};check={};fits={};ocom={};ofb={};credit={}
    cost={m:Counter() for m in A};phasecost=defaultdict(Counter);raw=Counter()
    for e in E:
        name=e["event"];ph=e.get("phase");r=e.get("root");k=e.get("k");m=e.get("arm")
        if name=="path":
            key=(ph,r,m,e["tag"],k);assert key not in P;P[key]=e
            physical({"trace":e["trace"],"result":e["Z"]},asdict(arena.specs[r]))
            L=len(e["trace"]);raw.update(episodes=1,steps=L);phasecost[ph].update(episodes=1,steps=L)
            for m in e["charged"]:cost[m].update(episodes=1,steps=L)
        elif name=="credit":
            assert r not in credit;credit[r]=e;cost[m].update(episodes=1,steps=e["steps"])
        elif name=="pick":picks[ph,r,m,e["tag"],k]=e
        elif name=="book":assert r not in B;B[r]=e
        elif name=="bind":assert r not in binds;binds[r]=e
        elif name=="offer":offers[r].append(e)
        elif name=="old_slot":assert r not in old_slot;old_slot[r]=e
        elif name=="select":select[m]=e
        elif name=="fit":fits[k]=e
        elif name=="checkpoint":check[k]=e
        elif name=="ordinary_commit":ocom[r]=e
        elif name=="ordinary_feedback":ofb[r]=e
    assert raw==end["counts"] and cost==end["bill"] and set(B)==set(bs["train"]+bs["held"])
    assert len({c["episodes"] for c in cost.values()})==1
    def path(ph,r,m,tag="policy",k=None):return P[ph,r,m,tag,k]
    def book(r):
        b=B[r];ph=b["phase"];k=b["k"];base=path(ph,r,"shared","base",k);z=b["Z"];old=b["old_y"]
        assert base["Z"]==z and base["seq"]<b["seq"] and b["mode"]==org["modes"][str(r)]
        seen=base["seen"];t0=b["old_t"];act=b["A"]
        if seen:
            h=binds[r];assert h["t"]==seen[0][0] and h["A"]==act!=seen[0][1] and h["seq"]<base["seq"]
        else:assert r not in binds and act is None
        if t0 is not None:
            h=old_slot[r];assert h["t"]==t0 and h["b"]==b["old_base"] and h["A"]==act and h["seq"]<base["seq"]
            assert ((h["old_score"]>1.e-12) if b["mode"]=="positive" else h["ord"]==int(b["mode"][-1]))
        else:assert r not in old_slot
        effective=t0 is not None and b["old_base"]!=act
        ts=[t for t,a in seen if (t0 is None or t<t0) and a!=act]
        assert ts==b["early_t"]==[e["t"] for e in offers[r]]
        for e in offers[r]:
            assert e["seq"]<base["seq"] and e["visible"]==base["trace"][e["t"]]["at"]["x"] and e["A"]==act
            assert e["prior_ticks"]==[t for t,a in seen if t<e["t"]] and e["ord"]==len(e["prior_ticks"])
        ys=b["Y"];assert len(ys)==len(ts)
        label=dict(zip(ts,ys))
        if effective:label[t0]=old
        else:assert old==z
        assert set(label)==set(map(int,b["bindings"]))
        for t,y in label.items():
            source,id_=b["bindings"][str(t)]
            if source=="fixed":
                row=path(ph,r,"shared","fixed_"+str(t),k);assert base["seq"]<row["seq"]<b["seq"]
            else:
                assert ph=="held";row=path(ph,r,id_);assert row["seq"]<base["seq"]
            assert row["Z"]==y and divergence(base,row)==(t,base["trace"][t]["at"]["action"],act)
        X=np.array([e["phi"] for e in offers[r]],dtype=float).reshape(-1,34)
        assert all(np.allclose(X[j,:7],[1.,t/13.,offers[r][j]["ord"]/13.,*np.eye(4)[act]]) for j,t in enumerate(ts))
        return b,X,ys
    train=[book(r) for r in bs["train"]];trcost={m:Counter() for m in A}
    for r in bs["train"]:
        b=B[r];k=b["k"];z=b["Z"];ys=[z]+[b["Y"][j] for j in range(len(b["Y"]))]
        if b["old_t"] is not None and b["old_base"]!=b["A"]:ys.append(b["old_y"])
        for y in ys:
            for m in (CK,CT):goals(trcost[m],y);addpair(trcost[m],"trial",y,z)
    for r,e in ofb.items():
        k=e["k"];only=e["only"]
        base=path("train",r,"shared","base",k) if r in credit else path("ordinary",r,"shared","base",k=k)
        assert e["Z"]==base["Z"] and e["natural"]==bool(base["seen"])
        if r in credit:assert credit[r]["steps"]==len(base["trace"])
        goals(trcost[G],base["Z"]);addpair(trcost[G],"trial",base["Z"],base["Z"])
        if not only:
            v=path("ordinary",r,G,"trial",k);diff=divergence(base,v)
            assert bool(diff)==(r in ocom)==e["paired"]
            if diff:
                c=ocom[r];assert diff==(c["t"],c["b"],c["a"]) and c["seq"]<v["seq"]<e["seq"]
            goals(trcost[G],v["Z"]);addpair(trcost[G],"trial",v["Z"],base["Z"])
        else:assert not e["paired"]
    for m in A:
        assert trcost[m]["n"]==cost[m]["episodes"];trcost[m].update(cost[m])
    assert end["ordinary_steps"]==sum(int(e["paired"])+int(e["natural"]) for e in ofb.values())
    assert sha_state(O/f"{i}_online.pt")==end["online"]
    with np.load(O/f"{i}_timing.npz") as wsave:weights={m:wsave[m] for m in (CK,CT)}
    grad=defaultdict(list);wt={CK:np.zeros(7),CT:np.zeros(34)}
    for k in range(8,97,8):
        f=fits[k];assert f["roots"]==bs["train"][k-8:k] and max(B[r]["seq"] for r in f["roots"])<f["seq"]
        for m in (CK,CT):
            assert np.allclose(wt[m],f["from_w"][m]);before=opts_and_grad(train[:k],wt[m])[0]
            wt[m]=np.array(f["to_w"][m]);after,resid=opts_and_grad(train[:k],wt[m])
            assert after>=before-1.e-7;grad[m].append(resid)
            if k in check:assert np.allclose(wt[m],check[k]["weights"][m])
    assert all(np.allclose(weights[m],wt[m]) for m in (CK,CT))
    nat={m:Counter() for m in NAMES};inst={m:Counter() for m in A};timec={m:Counter() for m in T if m!="local_old"}
    direct=defaultdict(Counter);basis=Counter();outcomes=[];samples={};expected={m:Counter() for m in timec}
    def base_and_sel(m,r):
        c=path("held",r,"shared","base")
        return (c if m=="base" else path("held",r,m)),c
    for m in A:
        ys=[path("panel",r,m)["Z"] for r in bs["panel"]];zs=[path("panel",r,"incumbent")["Z"] for r in bs["panel"]]
        sel=select[m];assert sel["decision"]["profiles"]=={"draft":ys,"current":zs}
        adopt=ys!=zs and all(y&z==z for y,z in zip(ys,zs))
        assert adopt==(sel["decision"]["role"]=="draft")==(end["kept"][m]=="draft");inst[m]["adopted"]=int(adopt)
    for r in bs["held"]:
        b,X,ys=book(r);ts=b["early_t"];n=len(ts);old=b["old_y"];z=b["Z"];ot=b["old_t"];act=b["A"]
        eff=ot is not None and act!=b["old_base"]
        base=path("held",r,"shared","base");assert path("held",r,"old")["Z"]==old
        oy=z if not eff else old
        assert oy==old
        basis.update(roots=1,prewindow=bool(n),effective_old_in_prewindow=bool(n) and eff,
                     old_not_fired_in_prewindow=bool(n) and ot is None,old_noop_in_prewindow=bool(n) and ot is not None and not eff,
                     no_eligible=not base["seen"],multi=n>=2,effective_old=eff,
                     paid_earlier_sites=n,held_fixed_extra=sum(x[0]=="fixed" for x in b["bindings"].values()),
                     held_bind_existing=sum(x[0]=="policy" for x in b["bindings"].values()))
        some=any(relation(y,old)=="gain" for y in ys)
        useful=any(relation(y,old)=="gain" and relation(y,z)=="gain" for y in ys)
        basis["can_beat_old"]+=some;basis["can_beat_old_and_base"]+=useful
        basis["strict_opportunity_beat_both"]+=eff and useful
        basis["any_early_loss_vs_old"]+=any(bool(old & ~y) for y in ys)
        basis["opportunity_before_impairment"]+=any(relation(y,old)=="gain" and
             (base["trace"][t]["at"]["x"][-1]==3) for y,t in zip(ys,ts))
        row={"life":i,"root":r,"mode":b["mode"],"action":act,"base":z,"old_clock":ot,"old_effective":int(eff),"old_result":old,
             "earlier_ticks":ts,"earlier_results":ys}
        for m in NAMES:
            a,c=base_and_sel(m,r);natural=nat[m];goals(natural,a["Z"]);addpair(natural,"vs_base",a["Z"],z)
            addpair(natural,"vs_old",a["Z"],old);addpair(natural,"vs_inc",a["Z"],path("held",r,"incumbent")["Z"])
            natural["changed_route"]+=bool(divergence(c,a))
            if m in A:
                ap=path("held",r,m,"installed");chosen=a if end["kept"][m]=="draft" else path("held",r,"incumbent")
                assert divergence(chosen,ap) is None and select[m]["seq"]<a["seq"]
                goals(inst[m],ap["Z"]);addpair(inst[m],"vs_inc",ap["Z"],path("held",r,"incumbent")["Z"])
        for m in timec:
            ct=timec[m];ee=expected[m];path_m=path("held",r,m);y=path_m["Z"];pk=picks["held",r,m,"policy",None]
            assert pk["A"]==act
            if m=="old":pp=np.zeros(n);po=1;qs=np.zeros(n)
            elif m=="first":
                pp=np.zeros(n)
                if n:pp[0]=1.
                po=float(not n);qs=np.ones(n)
            else:
                w=weights[m] if m in weights else np.zeros(7)
                pp,po,qs=dist(X,w)
            ix=next((j for j,t in enumerate(ts) if Random((org["seed"]*100000019+r)*31+t).random()<qs[j]),None)
            pick=([ts[ix],act,"early"] if ix is not None else [ot,act,"old"] if eff else None)
            assert pk["pick"]==pick and y==(ys[ix] if ix is not None else old)
            d=divergence(base,path_m);assert (not d) if pick is None else d==(pick[0],base["trace"][pick[0]]["at"]["action"],act)
            advance=ix is not None
            ct["preempted"]+=advance;ct["strict_earlier"]+=advance and eff
            if advance:
                addpair(ct,"earlier_vs_old",y,old)
                if eff:
                    addpair(ct,"strict_vs_old",y,old);ct["strict_ticks_earlier"]+=ot-pick[0]
                else:addpair(ct,"new_edit_vs_old",y,old)
            ct["captured_both"]+=relation(y,old)=="gain" and relation(y,z)=="gain"
            ct["missed_both"]+=useful and not (relation(y,old)=="gain" and relation(y,z)=="gain")
            ct["strict_captured_both"]+=eff and relation(y,old)=="gain" and relation(y,z)=="gain"
            ee["earlier_count"]+=1.-po
            for prob,target in [(po,old),*zip(pp,ys)]:
                ee["both"]+=prob*(target==3);addpair(ee,"vs_old",target,old,prob)
                ee["objective_vs_orig"]+=prob*gain(target,z)
                ee["beat_both"]+=prob*(relation(target,old)=="gain" and relation(target,z)=="gain")
            row[m+"_t"]=None if not pick else pick[0];row[m+"_y"]=y;row[m+"_p_early"]=float(1.-po)
            if m==CT and advance:
                ex=dict(life=i,root=r,A=act,chosen_t=pick[0],old_t=ot,old_effective=eff,base=z,chosen=y,old=old,
                        other_earlier=list(zip(ts,ys)),q=float(qs[ix]))
                if eff:samples.setdefault("strict_"+relation(y,old),ex)
                if eff and relation(y,old)=="gain" and relation(y,z)=="gain":samples.setdefault("strict_gain_over_both",ex)
        for l,h in ((CT,"old"),(CT,"first"),(CT,"neutral"),(CT,CK),(CT,G),(CK,"old"),("old","local_old"),(CT,"incumbent")):
            addpair(direct[l+"__"+h],"paired",path("held",r,l)["Z"],path("held",r,h)["Z"])
        outcomes.append(row)
    # Descriptive rate-matched constant hazard. Only durations and model probabilities set its rate; no terminal enters the matching.
    matched={}
    for m in (CK,CT):
        target=expected[m]["earlier_count"];ns=np.array([len(row["earlier_ticks"]) for row in outcomes])
        l=0.;h=1.
        for _ in range(55):
            mid=(l+h)/2
            if (1.-(1.-mid)**ns).sum()<target:l=mid
            else:h=mid
        q0=(l+h)/2;cmp=Counter()
        for row in outcomes:
            surv=1.;yy=row["earlier_results"];o=row["old_result"];z=row["base"]
            for y in yy:
                p0=surv*q0;cmp["both"]+=p0*(y==3);cmp["objective_vs_orig"]+=p0*gain(y,z)
                cmp["vs_old_net"]+=p0*gain(y,o);surv*=1-q0
            cmp["both"]+=surv*(o==3);cmp["objective_vs_orig"]+=surv*gain(o,z);cmp["earlier_count"]+=1.-surv
        assert abs(cmp["earlier_count"]-target)<1.e-8
        matched[m]=dict(q=q0,constant=cmp,learned=expected[m])
    witness=Counter()
    for k in range(8,97,8):
        r=bs["witness"][k//8-1]
        b=path("witness",r,CT,"before",k);a=path("witness",r,CT,"after",k)
        assert b["seq"]<fits[k]["seq"]<a["seq"]
        witness["n"]+=1;change=divergence(b,a);witness["changed"]+=bool(change)
        if change:
            addpair(witness,"changed",a["Z"],b["Z"]);rel=relation(a["Z"],b["Z"])
            samples.setdefault("witness_"+rel,dict(life=i,root=r,block_ends=k,before=picks["witness",r,CT,"before",k]["pick"],
                       after=picks["witness",r,CT,"after",k]["pick"],before_z=b["Z"],after_z=a["Z"]))
    curves={m:{} for m in A}
    for k in C["checks"]:
        for m in A:
            cc=Counter()
            for r in bs["curve"]:
                y=path("curve",r,m,k=k)["Z"];goals(cc,y)
                addpair(cc,"vs_old",y,path("curve",r,"old",k=0)["Z"])
                if k==0 and m in (CT,CK):assert divergence(path("curve",r,m,k=0),path("curve",r,"neutral",k=0)) is None
            cc.update(check[k]["bill"][m]);curves[m][k]=cc
    end_steps=min(curves[m][96]["steps"] for m in A)
    auc={m:trapez([x["steps"] for x in curves[m].values()],[x["both"]/x["n"] for x in curves[m].values()],end_steps) for m in A}
    trbasis=dict(roots=len(train),with_pre=sum(bool(len(x)) for b,x,y in train),early_branches=sum(len(x) for b,x,y in train),
                 different_feedback=sum(any(u!=b["old_y"] for u in ys) for b,x,ys in train),
                 different_signed_feedback=sum(any(gain(u,b["Z"])!=gain(b["old_y"],b["Z"]) for u in ys) for b,x,ys in train))
    return dict(i=i,physical=raw,phases=phasecost,practice=trcost,training_basis=trbasis,
                natural=nat,installed=inst,timing=timec,expected=expected,direct=direct,basis=basis,matched=matched,witness=witness,
                auc=auc,curves=curves,gradient_residuals=grad,examples=samples),outcomes

def main():
    exit_=s.read(O/"exit.json");assert exit_["complete"] and exit_["lives"]==C["lives"]
    assert all(s.v.digest(s.REPO/p)==v for p,v in s.read(O/"start.json")["inputs"].items())
    lives=[];rows=[]
    for i in C["lives"]:
        u,rr=life(i);lives.append(u);rows.extend(rr)
    result={};examples={}
    for field in ("physical","basis","training_basis","witness"):result[field]=sum_signed(u[field] for u in lives)
    for field in ("natural","installed","timing","expected","direct","phases","practice"):
        result[field]={m:sum_signed(u[field][m] for u in lives) for m in lives[0][field]}
    assert result["physical"]==exit_["counts"]
    result["by_life_dual"]={pair:[u["direct"][pair]["paired_dual_diff"] for u in lives] for pair in lives[0]["direct"]}
    result["matched"]={m:{k:sum_signed(u["matched"][m][k] for u in lives) for k in ("learned","constant")} for m in (CK,CT)}
    result["auc"]={m:sum(u["auc"][m] for u in lives)/len(lives) for m in A}
    result["curves"]={m:{k:sum_signed(u["curves"][m][k] for u in lives) for k in C["checks"]} for m in A}
    for u in lives:
        for k,v in u["examples"].items():examples.setdefault(k,v)
    s.save(O/"analysis.json",result);s.save(O/"by_life.json",lives);s.save(O/"examples.json",examples)
    with (O/"timing_cases.csv").open("x",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    with (O/"results.csv").open("x",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f);w.writerow(("life","arm","test_tasks","dual","deadline","integrity","gain_vs_old","loss_vs_old","trade_vs_old","same_vs_old","actual_advance","strict_advance","gain_strict","loss_strict","trade_strict","strict_same","captured_over_both","expected_dual","practiced_rollouts","practiced_steps","adopted","installed_dual"))
        for label,u in [("all",result),*((v["i"],v) for v in lives)]:
            for m in NAMES:
                n=u["natural"][m];tc=u["timing"].get(m,{});e=u["expected"].get(m);p=u["practice"].get(m);ins=u["installed"].get(m)
                w.writerow((label,m,*[n.get(z,0) for z in ("n","both","deadline","intact","vs_old_gain","vs_old_loss","vs_old_trade","vs_old_same")],
                     *[tc.get(z,0) if m in u["timing"] else None for z in ("preempted","strict_earlier","strict_vs_old_gain","strict_vs_old_loss","strict_vs_old_trade","strict_vs_old_same","captured_both")],
                     e["both"] if e is not None else None,p["episodes"] if p is not None else None,p["steps"] if p is not None else None,
                     ins["adopted"] if ins is not None else None,ins["both"] if ins is not None else None))
    print("sealed counts",dict(result["physical"]),dict(result["basis"]))
    for m in NAMES:print(m,result["natural"][m]["both"])
if __name__=="__main__":main()
