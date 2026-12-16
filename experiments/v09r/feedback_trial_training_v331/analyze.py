"""Read sealed V331 trajectories, retaining root-paired positive, null and adverse outcomes."""
from collections import Counter,defaultdict
from dataclasses import asdict
import gzip,json,math
from pathlib import Path
from source import HERE,v
from audit_296 import physical
from rfl_feedback_training_v331 import kind,relation,NAMES
C=json.loads((HERE/"contract.json").read_bytes())
ARMS=tuple(C["arms"])
OUT=HERE/"run1"
def record(path,data):
    with path.open("x",encoding="utf8") as f: json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False)

def divergence(a,b):
    for i,(x,y) in enumerate(zip(a["trace"],b["trace"])):
        if x["at"]["action"]!=y["at"]["action"]:
            assert a["trace"][:i]==b["trace"][:i] and x["at"]["x"]==y["at"]["x"]
            return i,x["at"]["action"],y["at"]["action"]
    assert a["trace"]==b["trace"] and a["z"]==b["z"]

def compare(count,label,new,old):
    d=divergence(old,new); rel=relation(new["z"],old["z"])
    count[label+"_n"]+=1;count[label+"_changed_action"]+=d is not None
    count[label+"_"+rel]+=1
    if d is not None:count[label+"_changed_"+rel]+=1
    return rel,d

def score(t,key,row):
    z=row["z"];t[key+"_n"]+=1;t[key+"_both"]+=z==3;t[key+"_deadline"]+=bool(z&1)
    t[key+"_integrity"]+=bool(z&2);t[key+"_steps"]+=len(row["trace"])

def summary(i):
    part={m:Counter() for m in ARMS}; total=Counter(); qstats=Counter()
    paths={m:{} for m in ARMS}; asks={}; answers={}; llms={}; choices={}; examples={}
    meta={}; wire=[]; sees=[]
    with gzip.open(OUT/f"life{i}.jsonl.gz","rt",encoding="utf8") as f:
        for idx,line in enumerate(f):
            x=json.loads(line); assert x["seq"]==idx
            role=x["event"]
            if role=="source":
                meta=x
                gr=v.ChangingArena(x["seed"]);gr.set_world(x["world"])
                allroots=[]
                for k,off in C["bank_offsets"].items():
                    rr=v.roots(gr,off,C["zones"],C["per_zone"][k])
                    assert sorted(rr)==sorted(x["banks"][k]);allroots+=rr
                assert len(allroots)==len(set(allroots))
            elif role=="journey":
                r=x["root"]; use=x["purpose"]
                physical({"trace":x["trace"],"result":x["z"]},asdict(gr.specs[r]))
                total["physical_rollouts"]+=1; total["physical_steps"]+=len(x["trace"])
                for m in x["arms"]:
                    p=part[m]; p["charged_episodes"]+=1;p["charged_steps"]+=len(x["trace"])
                    cat="practice" if use.startswith(("warm","dev","slot")) else "measurement"
                    p[cat+"_steps"]+=len(x["trace"]);p[cat+"_episodes"]+=1
                    if use!="warm_paid": paths[m][r,use]=x
                    if use.startswith("held_"):score(p,use,x)
            elif role=="trained":
                assert x["init"]!=x["warm"] and x["same_start"]
                wire.append(x); total["warm_pairs"]+=x["paired_count"]
            elif role=="fitted":
                assert x["steps"]>wire[0]["initial_steps"]
                wire.append(x)
            elif role=="ask":
                key=x["arm"],x["root"],x["slot"]
                assert key not in asks and x["edit"] in x["available"]
                asks[key]=x
            elif role=="answer":
                m,r,s=x["arm"],x["root"],x["slot"];k=m,r,s; req=asks[k]
                a=paths[m][r,"dev_current"];b=paths[m][r,"slot"+str(s)]
                assert req["seq"]<b["seq"]<x["seq"] and (a["z"],b["z"])==(x["Z"],x["Y"])
                t,old,act=divergence(a,b)
                assert f"t{t}-a{act}"==x["edit"]==req["edit"]
                assert NAMES[kind(b["z"],a["z"])]==x["actual"]
                assert (len(a["trace"]),len(b["trace"]))==tuple(x["steps"])
                answers[k]=x; p=part[m]
                p[f"slot{s}_n"]+=1; p[f"slot{s}_"+x["relation"]]+=1
                if x["old_probs"] is not None:
                    y=kind(b["z"],a["z"])
                    p["prequential_nll_total"]-=math.log(max(x["old_probs"][y],1e-30))
                    p["prequential_n"]+=1
                    p["new_receipt_raises_own_actual_prob"]+=x["new_probs"][y]>x["old_probs"][y]
            elif role=="llm":
                assert x["slot"]==2
                llms[x["root"]]=x; qstats["calls"]+=1; qstats["valid"]+=x["valid"]
                qstats["seconds"]+=x["elapsed"]
                for k in ("prompt_eval_count","eval_count"):qstats[k]+=x["response"].get(k,0)
                # Own first answer must precede the frozen-model call.
                a=answers["gru_qwen",x["root"],1]
                inp=json.loads(x["request"]["messages"][-1]["content"])
                hist=inp["your_recent_experiments_old_and_new_goal_bits"][-1]
                assert a["seq"]<x["seq"] and (hist["Z"],hist["Y"])==(a["Z"],a["Y"])
            elif role=="witness":
                sees.append(x)
            elif role=="adopt":
                m=x["arm"];assert len(x["decision"]["profiles"]["current"])==24
                choices[m]=x["decision"]["role"]
            elif role=="closed":
                assert (total["physical_rollouts"],total["physical_steps"])==(x["counts"]["physical_episodes"],x["counts"]["physical_steps"])
                for m in ARMS:
                    assert part[m]["charged_steps"]==x["counts"][m+"_steps"] and part[m]["charged_episodes"]==x["counts"][m+"_episodes"]
    assert set(choices)==set(ARMS) and len(wire)==3
    for m in ARMS:
        p=part[m];p["adopt_draft"]+=choices[m]=="draft"
        for r in meta["banks"]["held"]:
            warm,post,base,keep=(paths[m][r,k] for k in ("held_warm","held_draft","held_current","held_installed"))
            assert divergence(keep,post if choices[m]=="draft" else base) is None
            for key,a,b in (("after_vs_warm",post,warm),("draft_vs_inc",post,base),("kept_vs_inc",keep,base)):
                compare(p,key,a,b)
            change=divergence(base,post)
            if change:
                t,prior,act=change
                entry=next(x for x in post["actions"] if x[0]==t)
                assert entry[1:3]==[prior,act]
                fact=kind(post["z"],base["z"]); belief=entry[-1]
                p["deployed_edit_n"]+=1
                p["deployed_edit_belief_sum"]+=belief["value"]
                p["deployed_edit_direction_sum"]+=(0,1,-1)[fact]
                if "probs" in belief:
                    p["deployed_edit_nll_sum"]-=math.log(max(1e-30,belief["probs"][fact]))
        for r in meta["banks"]["panel"]:
            a,b=paths[m][r,"panel_current"],paths[m][r,"panel_draft"]
            compare(p,"panel_draft_vs_inc",b,a)
        panel_improved=p["panel_draft_vs_inc_gain"]>0 and not(p["panel_draft_vs_inc_loss"] or p["panel_draft_vs_inc_trade"])
        assert (choices[m]=="draft")==panel_improved
    for x in sees:
        m,r,s=x["arm"],x["root"],x["source_root"]
        before,after=paths[m][r,"before_receipt"],paths[m][r,"after_receipt"]
        assert r in meta["banks"]["witness"] and s in meta["banks"]["development"]
        ans=answers.get((m,s,2))
        if ans: assert ans["seq"]<before["seq"]<after["seq"]
        z,d=compare(part[m],"witness",after,before)
        if d:
            pre,post=before["actions"],after["actions"]
            at=next((a for a in pre if a[0]==d[0]),None)
            bt=next((a for a in post if a[0]==d[0]),None)
            examples.setdefault(m+"_"+z,dict(life=i,seed=meta["seed"],source=s,root=r,receipt=ans,
                                             asked=asks.get((m,s,2)),before_Z=before["z"],after_Z=after["z"],
                                             divergence=d,old_judgment=at,new_judgment=bt))
            if ans and ans["prediction_falsified"]:
                part[m]["witness_changed_after_falsified"]+=1
                examples.setdefault(m+"_falsified_"+z,dict(life=i,seed=meta["seed"],source=s,root=r,
                   receipt=ans,asked=asks[m,s,2],before_Z=before["z"],after_Z=after["z"],divergence=d))
    for r,llm in llms.items():
        k=("gru_qwen",r,2)
        if not llm["valid"]:
            assert k not in answers;continue
        q,a=asks[k],answers[k];choice=q["edit"]
        alts={asks[m,r,s]["edit"] for m in ("hand","gru") for s in (1,2)}
        novel=choice not in alts
        qstats["first_legal_menu_item"]+=q["available"][0]==choice
        qstats["last_legal_menu_item"]+=q["available"][-1]==choice
        qstats["different_from_own_native_slot2"]+=choice!=q["native_edit"]
        qstats["not_tried_by_other_arms_on_same_root"]+=novel
        if novel: qstats["novel_"+a["relation"]]+=1
        qstats["claimed_"+q["expected"]]+=1
        qstats["observed_"+a["actual"]]+=1
        qstats["forecast_"+q["expected"]+"_actual_"+a["actual"]]+=1
        qstats["correct"]+=not a["prediction_falsified"]
        qstats["after_first_harm_or_same"]+=answers["gru_qwen",r,1]["actual"]!="gain"
        ex=dict(seed=meta["seed"],root=r,guess=llm["parsed"],observed=a["actual"],
                reference=a["Z"],changed=a["Y"],other_edits=sorted(alts),native=q["native_edit"])
        examples.setdefault("qwen_"+("novel_" if novel else "")+a["actual"],ex)
    # Same held roots; B and C warm policies start byte-identical and must act alike.
    direct=Counter()
    for r in meta["banks"]["held"]:
        assert divergence(paths["gru"][r,"held_warm"],paths["gru_qwen"][r,"held_warm"]) is None
        for a,b in (("gru","hand"),("gru_qwen","gru"),("gru_qwen","hand")):
            for use in ("held_draft","held_installed"):
                compare(direct,f"{a}_vs_{b}_{use}",paths[a][r,use],paths[b][r,use])
    for m in ("gru","gru_qwen"):
        import hashlib,torch
        def saved_hash(filename):
            state=torch.load(OUT/filename,map_location="cpu",weights_only=True)
            h=hashlib.sha256()
            for t in state.values(): h.update(t.numpy().tobytes())
            return h.hexdigest()
        assert wire[0]["warm"]==saved_hash(f"{i}_warm.pt")
        assert next(x["final"] for x in wire[1:] if x["arm"]==m)==saved_hash(f"{i}_{m}.pt")
    return dict(life=i,world=meta["world"],token=meta["actual_incumbent"],seed=meta["seed"],total=total,groups=part,
                qwen=qstats,comparisons=direct,examples=examples,training=wire)

def main():
    assert json.loads((OUT/"exit.json").read_bytes())["complete"]
    meta=json.loads((OUT/"start.json").read_bytes())
    from source import REPO
    assert all(v.digest(REPO/p)==h for p,h in meta["inputs"].items())
    lives=[summary(i) for i in C["source_indices"]]
    groups={m:Counter() for m in ARMS}; sums=Counter();qc=Counter(); comps=Counter(); examples={}
    for w in lives:
        sums.update(w["total"]);qc.update(w["qwen"]);comps.update(w["comparisons"])
        for m in ARMS:groups[m].update(w["groups"][m])
        for k,z in w["examples"].items(): examples.setdefault(k,z)
    epochs={m:[w["groups"][m]["held_draft_both"]-w["groups"][m]["held_current_both"] for w in lives] for m in ARMS}
    result=dict(groups=groups,physical=sums,qwen=qc,direct=comps,by_life_net_draft_dual=epochs,
                inference_unit="8 paired policy lineages; held roots and episodes nested, descriptive only")
    record(OUT/"by_life.json",lives); record(OUT/"summary.json",result);record(OUT/"examples.json",examples)
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=="__main__":main()

