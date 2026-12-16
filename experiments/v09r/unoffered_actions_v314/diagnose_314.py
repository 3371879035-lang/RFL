"""Ask why paid counterexamples do not automatically become usable policies."""
from collections import Counter,defaultdict
from math import log
import json

from run_314 import C,HERE,OUT,read,write
from audit_296 import relation


def information(g,h,w):
    return sum((1-w)*a*log(a/z)+w*b*log(b/z)
               for a,b in zip(g,h,strict=True)
               if (z:=(1-w)*a+w*b)>0)


def loss_marginal(p):
    return tuple(sum(p[j::4]) for j in range(4))


def main():
    total=Counter()
    examples={}
    for i in range(C["life_count"]):
        seed=C["seed_start"]+i
        e=read(OUT/"data"/f"{seed}.json.gz")
        paid=defaultdict(list)
        for row in e["events"]:
            typ=row["kind"]
            if typ=="cycle":
                base={}
                wave=row["wave"]
            elif typ=="question":
                p=row["prior"]
                _,miss=tuple(row["prefix"]["observed"])[1:]
                total["questions_with_immediate_loss_in_missing"]+=bool(miss&row["prefix"]["missing"])
                total["joint_information"]+=p["information"]
                m=information(loss_marginal(p["global_p"]),loss_marginal(p["local_p"]),p["weight"])
                total["loss_mask_information"]+=m
                total["process_information_given_loss"]+=p["information"]-m
            elif typ=="answer":
                q=row["answers"]["hypothesis"]
                f=q["whole"]
                x,y=q["process"]["left"][2],q["process"]["right"][2]
                pos=f["question"]
                paid[pos["start"],pos["target"]].append(pos["tick"])
                if x&~y and not y&~x:
                    total["locally_preserved_"+relation(f["after"],f["before"])]+=1
            elif typ=="drafts":
                front={k:tuple(v) for k,v in paid.items()}
                layer=len(row["plans"]["hypothesis"]["layers"])-1
            elif typ=="adopt" and row["decision"]["role"]!="current":
                paid=defaultdict(list)
            elif typ=="run":
                if row["role"]=="held_base":
                    base[row["case"]]=row
                elif row["role"]=="held_hypothesis":
                    old=base[row["case"]]
                    q=next(((t,b,k,j) for t,r in enumerate(row["route"]) for a,b,k,j in r["pulses"]
                            if a==layer),None)
                    if q:
                        t,a,b,axis=q
                        assert old["trace"][:t]==row["trace"][:t]
                        aa,bb=old["trace"][t],row["trace"][t]
                        assert aa["at"]["action"]==a and bb["at"]["action"]==b
                        assert (a,b) in front
                        tm=front[a,b]
                        timing="earlier_than_paid" if t<min(tm) else "later_than_paid" if t>max(tm) else "within_range"
                        effect=relation(row["result"],old["result"])
                        total[timing+"_"+effect]+=1
                        lost=int(aa["missed"])+2*int(aa["damaged"])
                        total[("had_local_loss_" if lost else "no_local_loss_")+effect]+=1
                        if effect=="loss":
                            examples.setdefault(timing+"_loss",dict(seed=seed,wave=wave,case=row["case"],time=t,
                                from_to=[a,b],axis=axis,trial_times=tm,old=old["result"],new=row["result"]))
                    else:
                        assert old["trace"]==row["trace"]
    lives=json.loads((HERE/"analysis2/per_life.json").read_bytes())
    deltas=[sum(x["held_both_hypothesis"]-x["held_both_coverage"] for x in r["stages"].values())
            for r in lives]
    write(HERE/"analysis2/transfer_gap.json",dict(counts=total,examples=examples,
          lives_hypothesis_both_direction={k:sum((a>0)-(a<0)==j for a in deltas)
                                           for k,j in (("more",1),("same",0),("fewer",-1))}))


if __name__=="__main__":
    main()
