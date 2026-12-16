"""Pull illustrative events and paired limitations from finished evidence only."""
from pathlib import Path
import csv,json,gzip
from collections import Counter
import numpy as np
P=Path(__file__).resolve().parent;A=P/"analysis1";D=P/"run1"/"data"
cases=list(csv.DictReader((A/"cases.csv").open(encoding="utf8")));inc=list(csv.DictReader((A/"inquiries.csv").open(encoding="utf8")))
def row(s,f,a):return next(v for v in cases if v["family"]==f and int(v["seed"])==s and v["arm"]==a)
def residual(e):return (e[4]-e[3]-(e[5] if e[2]!=2 else 0)-(e[6] if e[2]!=1 else 0))%5
def pairlist(ev,ids):return [[ev[x],ev[y]] for x,y in ids]
grow=None;veto=None;coverage={};wins={};actions={}
for path in sorted(D.glob("*.json.gz")):
    with gzip.open(path,"rt",encoding="utf8") as f:z=json.load(f)
    s=z["seed"];fam=z["family"];v=z["arms"]["grow_whole"];ev=v["events"];hold=z["contexts"][12:];support=z["contexts"][:12]
    if fam in ("legacy_three","new_table"):
        prog=np.array(v["programs"][v["last"]]);world=np.array(z["external_plant"])[0];bad=np.argwhere(prog!=world).tolist()
        masks=[sum(1<<i for i in range(4) if any(vv[x]!=vv[x^(1<<i)] for x in range(16))) for vv in world]
        unloc=[(j,x) for j,x in bad if all((x&masks[j])!=(u&masks[j]) for u in support)]
        k=fam+("_"+str(z["meta"]["drawn_arity"]) if fam=="new_table" else "");co=coverage.setdefault(k,Counter())
        co["worlds"]+=1;co["incomplete"]+=bool(bad);co["incomplete_only_absent_keys_even_given_structure"]+=bool(bad) and len(bad)==len(unloc)
        co["all_stage_context_misses"]+=len(bad);co["absent_key_misses"]+=len(unloc)
    rr=row(s,fam,"grow_whole");wins.setdefault(fam,{})
    for name in z["arms"]:
        ctrl=row(s,fam,name);pair=(int(rr["last_all"]),int(ctrl["last_all"]))
        wins[fam].setdefault(name,Counter())[str(pair)]+=1
    for n,i in enumerate(v["investigations"]):
        for m,q in enumerate(i["queries"]):
            if grow is not None or fam!="new_table" or z["meta"]["drawn_arity"]!=3 or i["verdict"]!="supported":continue
            e=ev[q["ref"]];b=q["pre"];c=q["post"];j=e[2]-1
            if b["kind"]!="built" or c["kind"]!="built" or -1 in b["residual"] or residual(e) in b["residual"]:continue
            if min(k.bit_count() for k in b["codes"])>=min(k.bit_count() for k in c["codes"]):continue
            grow=dict(selection="First sorted fresh arbitrary-table case of drawn arity 3 with a definite prediction from every built alternative, all contradicted, larger minimal projection, and supported proposal in that inquiry. Illustration only.",
                source=path.name,seed=s,heldout=hold,incident=ev[i["trigger"]],event=e,before=b,after=c,old_at_same_history=q["closed_same_history"],
                follow_probe=None if m+1==len(i["queries"]) else dict(e=ev[i["queries"][m+1]["ref"]],**i["queries"][m+1]),
                stage=j,expression=i["descriptions"][j],whole_verdict=i["verdict"],
                whole_pairs=pairlist(ev,i["whole_pairs"]),heldout_evaluations=[dict(x=x,goals=[(s+3*x+scope)%5 for scope in range(3)],before=v["external"][i["before"]][0][x],after=v["external"][i["after"]][0][x]) for x in hold])
        if veto is None and i["selected"] not in (i["before"],i["proposal"]) and any(ev[a][2]==0 for a in i["new_failures"]):
            later=next((d for d in v["investigations"][n+1:] if d["verdict"]=="supported" and d["after"]!=i["selected"]),None)
            other=z["arms"]["grow_parts"]["investigations"]
            if later and n<len(other) and other[n]["t"]==i["t"] and other[n]["after"]==i["selected"] and z["arms"]["grow_parts"]["events"][:i["whole_pairs"][-1][1]+1]==ev[:i["whole_pairs"][-1][1]+1]:
                veto=dict(selection="First sorted actual partial candidate for which a prospective whole task regresses, the ablation writes on the very same receipt prefix, and a later different candidate is adopted. Illustration only.",
                    source=path.name,seed=s,incident=ev[i["trigger"]],before=i["before"],proposal=i["proposal"],selected=i["selected"],after=i["after"],local=i["parts"],local_pairs=pairlist(ev,i["local_pairs"]),
                    prospective=pairlist(ev,i["whole_pairs"]),counterexamples=i["new_failures"],parts_only_after=other[n]["after"],later=dict(trigger=ev[later["trigger"]],proposal=later["proposal"],tested=later["tested"],after=later["after"],verdict=later["verdict"]))
for q in inc:
    if q["arm"]!="grow_whole":continue
    z=actions.setdefault(q["family"],Counter())
    z["selected_changes"]+=int(q["selected_change"]);z["partial"]+=int(q["partial"]);z["partial_allowed"]+=int(q["partial"]) and int(q["written"]);z["veto"]+=int(q["blocked"])
    z["veto_with_any_held_regression"]+=int(q["blocked"]) and int(q["held_harms"])>0
    z["veto_with_held_net_gain"]+=int(q["blocked"]) and int(q["held_net"])>0
    z["writes_with_held_regression"]+=int(q["written"]) and int(q["held_harms"])>0
for n,obj in (("cases_illustrated.json",{"constructed":grow,"partial":veto}),("paired_and_limits.json",dict(paired=wins,expressivity=coverage,decisions=actions))):
    with (A/n).open("x",encoding="utf8") as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
print(json.dumps({"case_names":[grow["source"],veto["source"]],"expressivity":coverage,"decisions":actions}))
