"""Stored only: reconstruct paired costs, dynamics, actionable forecasts and deployment outcomes."""
import csv
import gzip
import hashlib
import json
import math
import time
from collections import Counter,defaultdict
from dataclasses import asdict
from pathlib import Path

import runner332 as s
import torch
from audit_296 import physical
from rfl_feedback_training_v331 import NAMES,kind,relation

A=s.A;H=s.H;C=s.C;O=s.OUT
def read(path):return json.loads(path.read_bytes())
def sha_state(path):
    h=hashlib.sha256()
    for t in torch.load(path,map_location="cpu",weights_only=True).values():h.update(t.numpy().tobytes())
    return h.hexdigest()
def divergence(old,new):
    for t,(x,y) in enumerate(zip(old["trace"],new["trace"])):
        if x["at"]["action"]!=y["at"]["action"]:
            assert old["trace"][:t]==new["trace"][:t] and x["at"]["x"]==y["at"]["x"]
            return t,x["at"]["action"],y["at"]["action"]
    assert old["trace"]==new["trace"] and old["Z"]==new["Z"]
    return None
def compare(c,key,new,old):
    d=divergence(old,new);rel=relation(new["Z"],old["Z"])
    c[key+"_n"]+=1;c[key+"_moved"]+=d is not None
    c[key+"_"+rel]+=1
    if d:c[key+"_moved_"+rel]+=1
    c[key+"_net"]+=(1 if rel=="gain" else -1 if rel in ("loss","trade") else 0)
    return rel,d
def goals(c,key,r):
    z=r["Z"];c[key+"_n"]+=1;c[key+"_both"]+=z==3;c[key+"_on_time"]+=bool(z&1);c[key+"_intact"]+=bool(z&2)
def proper(c,key,pp,y):
    assert len(pp)==3 and min(pp)>=0 and abs(sum(pp)-1)<1.e-5
    c[key+"_n"]+=1;c[key+"_brier"]+=sum((p-int(j==y))**2 for j,p in enumerate(pp))
    c[key+"_nll"]-=math.log(max(pp[y],1.e-30))
    c[key+"_forecast"]+=pp[1]-pp[2];c[key+"_observed"]+=(0,1,-1)[y]
def pred_on_edit(row,t,old,new):
    e=next(x for x in row["judgments"] if x[0]==t)
    assert e[1:3]==[old,new]
    return e[-1]
def trapez(xs,ys,end):
    area=0.
    for xa,xb,ya,yb in zip(xs[:-1],xs[1:],ys[:-1],ys[1:],strict=True):
        if xa>=end:break
        frac=(min(end,xb)-xa)/(xb-xa)
        area+=(xb-xa)*frac*(ya+(yb-ya)*frac/2)
    return area/end

def life(i):
    with gzip.open(O/f"{i}.jsonl.gz","rt",encoding="utf8") as f:events=[json.loads(line) for line in f]
    assert all(x["seq"]==j for j,x in enumerate(events))
    origin=events[0];end=events[-1];assert origin["event"]=="origin" and end["event"]=="end" and origin["life"]==i
    bs=origin["banks"];seed=origin["seed"]
    arena=s.v.ChangingArena(seed);arena.set_world(origin["world"])
    for k,(off,n) in C["banks"].items():
        gr=s.v.roots(arena,off,C["zones"],n);assert set(gr)==set(bs[k])
    assert len(set(sum(bs.values(),[])))==sum(map(len,bs.values()))
    paths={};commit={};facts={};holds={};natural={};choices={};wits={};com_f={};com_a={};cp={}
    bills={m:Counter() for m in A};total=Counter()
    for x in events:
        name=x["event"];m=x.get("arm");r=x.get("root")
        if name=="path":
            key=(x["phase"],x["k"],r,m,x["tag"]);assert key not in paths;paths[key]=x
            physical({"trace":x["trace"],"result":x["Z"]},asdict(arena.specs[r]))
            total.update(episodes=1,steps=len(x["trace"]))
            for arm in x["charged"]:bills[arm].update(episodes=1,steps=len(x["trace"]))
        elif name=="commit":assert (r,m) not in commit;commit[r,m]=x
        elif name=="feedback":facts[r,m]=x
        elif name=="keep":holds[r,m]=x
        elif name=="natural":natural[r,m]=x
        elif name=="select":choices[m]=x
        elif name=="witness_link":wits[r,m]=x
        elif name=="checkpoint":cp[x["k"]]=x
        elif name=="common_forecast":com_f[r]=x
        elif name=="common_answer":com_a[r]=x
    assert total==end["counts"] and bills==end["bill"] and sets_equal(choices,A)
    result={m:Counter() for m in (*A,"start")}
    examples={};curves={m:{} for m in A};eff={m:{} for m in A}
    nat_sum=Counter();pay_sum=Counter()
    for j,r in enumerate(bs["train"],1):
        base=paths["train",j,r,"shared","incumbent"];z=base["Z"]
        for m in A:
            c=result[m];a=paths["train",j,r,m,"trial"];y=a["Z"];key=(r,m)
            c["reference_failed"]+=z!=3;c["reference_succeeded"]+=z==3;c["training_roots"]+=1
            assert (a["seq"]<base["seq"])==(m!=H)
            t=divergence(base,a);nx=natural[key]
            assert bool(t)==(key in commit)==(key in facts) and (key in holds)!=bool(t)
            assert nx["steps"]==bool(nx["n"]);nat_sum[m]+=nx["steps"]
            if t:
                req=commit[key];ret=facts[key];pp=req["marginal"]
                assert (req["tick"],req["base"],req["action"])==t
                assert req["visible"]==base["trace"][t[0]]["at"]["x"] and all(u<t[0] for u in req["prior_ticks"])
                assert req["seq"]<a["seq"] and max(base["seq"],a["seq"])<ret["seq"]<nx["seq"]
                assert (req["conditional"] is not None)==(m==H and z!=3)
                if m==H:assert base["seq"]<req["seq"]
                else:assert req["seq"]<a["seq"]<base["seq"]
                assert (z,y)==(ret["Z"],ret["Y"]) and ret["read_marginal"]==pp and ret["relation"]==relation(y,z)
                did=z!=3 or m in ("live_all","live_marginal")
                assert did==ret["did_update"] and ret["paired_steps"]==int(did);pay_sum[m]+=did
                label=kind(y,z)
                if m=="live_marginal":
                    assert abs(ret["marginal_loss"]+math.log(max(pp[label],1.e-30)))<1.e-4
                c["pair_available"]+=1;c["pair_update"]+=did;c["paid_on_original_success"]+=did and z==3
                c["paid_on_original_failure"]+=did and z!=3
                c["trained_on_spoiled_success"]+=did and z==3 and label==2
                c["pair_true_probability_rose"]+=did and ret["post_marginal"][label]>pp[label]
                c["spoiled_success"]+=z==3 and label==2
                c["trial_"+ret["relation"]]+=1
                if did:proper(c,"paired_pre",pp,label)
                if ret["read_value"]>0 and label==2:c["acted_optimistic_harm"]+=1
            else:
                assert holds[key]["no_untested_target"] and holds[key]["seq"]<nx["seq"]
                c["kept_without_pair"]+=1
            if j%2==0:
                side=wits[key];w=bs["witness"][j//2-1];assert side["witness"]==w
                before=paths["witness",j,w,m,"before"];after=paths["witness",j,w,m,"after"]
                assert before["seq"]<after["seq"]<nx["seq"]
                earned=bool(t and facts[key]["did_update"])
                assert side["updated"]==earned
                if earned:assert facts[key]["seq"]<before["seq"]
                rel,d=compare(c,"witness",after,before)
                if not earned:assert not d
                if earned:
                    c["witness_with_receipt"]+=1;c["witness_effective_moved"]+=bool(d)
                if d:
                    ret=facts[key]
                    example=dict(life=i,seed=seed,source_root=r,witness_root=w,trial=[ret["t"],ret["b"],ret["a"]],
                                 Z=ret["Z"],Y=ret["Y"],judged_before=ret["read_marginal"],judged_after=ret["post_marginal"],
                                 next_action=d,next_before=before["Z"],next_after=after["Z"])
                    examples.setdefault(m+"_"+rel,example)
                    if kind(ret["Y"],ret["Z"])==2:examples.setdefault(m+"_after_harm_"+rel,example)
        if j in cp:
            assert all(cp[j]["bill"][m]["episodes"]==2*j for m in A)
    for m in A:
        c=result[m];assert nat_sum[m]+pay_sum[m]==end["updates"][m]
        assert sha_state(O/f"{i}_{m}.pt")==end["final"][m]==cp[48]["weights"][m]
        assert cp[0]["weights"][m]==end["initial"]
        for k in C["checkpoints"]:
            a=Counter()
            for r in bs["curve"]:
                base=paths["curve",0,r,"shared","incumbent"]
                new=paths["curve",0,r,"shared","start"] if k==0 else paths["curve",k,r,m,"draft"]
                goals(a,"goals",new);compare(a,"vs_orig",new,base)
            curves[m][k]=dict(both=a["goals_both"],net=a["vs_orig_net"],episodes=2*k,
                              input_steps=cp[k]["bill"][m].get("steps",0),tasks=len(bs["curve"]))
        ys=[];zs=[]
        for r in bs["panel"]:
            b=paths["panel",None,r,"shared","incumbent"];a=paths["panel",None,r,m,"draft"]
            ys.append(a["Z"]);zs.append(b["Z"])
            assert max(a["seq"],b["seq"])<choices[m]["seq"]
        expected=(ys!=zs and all(y&z==z for y,z in zip(ys,zs,strict=True)))
        keep=choices[m]["decision"]["role"]
        assert expected==(keep=="draft") and keep==end["installed"][m]
        c["adopted"]+=expected
        assert ys==choices[m]["decision"]["profiles"]["draft"] and zs==choices[m]["decision"]["profiles"]["current"]
        for r in bs["held"]:
            base=paths["held",None,r,"shared","incumbent"];start=paths["held",None,r,"shared","start"]
            new=paths["held",None,r,m,"draft"];used=paths["held",None,r,m,"installed"]
            assert min(new["seq"],used["seq"])>choices[m]["seq"]
            assert divergence(used,new if expected else base) is None
            for k,p in (("base",base),("start",start),("draft",new),("installed",used)):goals(c,k,p)
            compare(c,"draft_vs_start",new,start)
            rel,dx=compare(c,"draft_vs_inc",new,base)
            compare(c,"installed_vs_inc",used,base)
            if dx:
                belief=pred_on_edit(new,*dx)
                proper(c,"acted",belief["probs"],kind(new["Z"],base["Z"]))
            if m==A[0]:
                _,b0=compare(result["start"],"draft_vs_inc",start,base)
                if b0:proper(result["start"],"acted",pred_on_edit(start,*b0)["probs"],kind(start["Z"],base["Z"]))
    direct={}
    for left,right in ((A[-1],H),("live_fail",H),("live_all","live_fail"),("live_marginal","live_all"),("live_all",H)):
        d=Counter()
        for r in bs["held"]:
            for k in ("draft","installed"):
                x=paths["held",None,r,left,k];y=paths["held",None,r,right,k]
                compare(d,k,x,y);d[k+"_dual_difference"]+=int(x["Z"]==3)-int(y["Z"]==3)
        direct[left+"-minus-"+right]=d
    for r in bs["held"]:
        original=paths["held",None,r,"shared","incumbent"]
        if not original["seen"]:
            assert r not in com_f and r not in com_a
            continue
        x=com_f[r]; ans=com_a[r];y=paths["held",None,r,"shared","common_probe"]
        assert x["seq"]<y["seq"]<ans["seq"]
        assert (ans["Z"],ans["Y"])==(original["Z"],y["Z"])
        assert divergence(original,y)==(x["t"],x["b"],x["a"])
        for m in (*A,"start"):
            value,ps=x["predictions"][m];assert abs(value-(ps[1]-ps[2]))<1.e-6
            proper(result[m],"common",ps,kind(ans["Y"],ans["Z"]))
    equal_step_end=min(curves[m][48]["input_steps"] for m in A)
    for m in A:
        c=result[m];c["practice_steps"]+=bills[m]["steps"];c["practice_episodes"]+=bills[m]["episodes"]
        for k in ("both","net"):
            rows=list(curves[m].values())
            ys=[x[k]/x["tasks"] for x in rows]
            eff[m][k+"_auc_at_equal_pairs"]=trapez([x["episodes"] for x in rows],ys,96)
            eff[m][k+"_auc_at_equal_steps"]=trapez([x["input_steps"] for x in rows],ys,equal_step_end)
        eff[m]["common_steps_endpoint"]=equal_step_end
    return dict(life=i,seed=seed,total=total,groups=result,curves=curves,area=eff,direct=direct,examples=examples)
def sets_equal(a,b):return set(a)==set(b)

def main():
    assert read(O/"exit.json")["complete"] and all(s.v.digest(s.REPO/p)==h for p,h in read(O/"start.json")["inputs"].items())
    lives=[life(i) for i in C["source_indices"]]
    groups={m:Counter() for m in (*A,"start")}
    curves={m:{k:Counter() for k in C["checkpoints"]} for m in A}
    area={m:Counter() for m in A}
    total=Counter();direct=defaultdict(Counter);examples={}
    for u in lives:
        total.update(u["total"])
        for m,v in u["groups"].items():groups[m].update(v)
        for m in A:
            area[m].update(u["area"][m])
            for k,v in u["curves"][m].items():curves[m][k].update(v)
        for n,q in u["direct"].items():direct[n].update(q)
        for k,x in u["examples"].items():examples.setdefault(k,x)
    assert total==read(O/"exit.json")["counts"]
    mean_area={m:{k:v/len(lives) for k,v in area[m].items()} for m in A}
    dl={k:[u["direct"][k]["draft_dual_difference"] for u in lives] for k in direct}
    summary=dict(counts=total,groups=groups,curves=curves,mean_area=mean_area,direct=direct,paired_life_dual=dl,
                 same_question_unit="one preassigned uniformly sampled feasible held intervention per eligible root",
                 study_unit="8 fixed continuing lineages; not independent replication for each episode")
    s.save(O/"analysis.json",summary);s.save(O/"by_life.json",lives);s.save(O/"examples.json",examples)
    cols=("practice_episodes","practice_steps","pair_update","paid_on_original_success","trained_on_spoiled_success",
          "witness_with_receipt","witness_moved","witness_gain","witness_loss","witness_trade","start_both",
          "draft_n","draft_both","draft_on_time","draft_intact","draft_vs_inc_gain","draft_vs_inc_loss",
          "draft_vs_inc_trade","draft_vs_inc_same","adopted","installed_both","acted_n","common_n")
    with (O/"results.csv").open("x",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f);w.writerow(("life","arm",*cols,"acted_mean_forecast","acted_mean_outcome","common_mean_brier"))
        for n,rows in [("all",groups),*((u["life"],u["groups"]) for u in lives)]:
            for m in A:
                a=rows[m];w.writerow((n,m,*(a[x] for x in cols),
                     a["acted_forecast"]/max(a["acted_n"],1),a["acted_observed"]/max(a["acted_n"],1),a["common_brier"]/a["common_n"]))
    with (O/"curves.csv").open("x",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f);w.writerow(("life","arm","paid_roots","check_roots","both","net_vs_incumbent","training_rollouts","actual_training_steps"))
        for n,q in [("all",curves),*((u["life"],u["curves"]) for u in lives)]:
            for m in A:
                for k,v in q[m].items():w.writerow((n,m,k,v["tasks"],v["both"],v["net"],v["episodes"],v["input_steps"]))
    print("sealed",len(lives),"lives, counts",dict(total))
    for m in A:
        p=groups[m];print(m,{k:p[k] for k in ("pair_update","practice_steps","draft_both","adopted","installed_both","acted_n","common_n")})
if __name__=="__main__":main()

