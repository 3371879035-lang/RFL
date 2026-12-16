"""Descriptive localization on V334's already paid cases; no rollout, model fit or policy selection."""
from collections import defaultdict,Counter
import numpy as np
from read334 import O,s,evlist,dist,gain,relation,sum_signed
def main():
    summary=defaultdict(Counter);by=defaultdict(lambda:defaultdict(Counter))
    sampled=defaultdict(Counter);samples={}
    for i in range(8):
        E=evlist(O/f"{i}.jsonl.gz");offers=defaultdict(list);picks={};fits={}
        for e in E:
            if e["event"]=="offer":offers[e["root"]].append(e["phi"])
            elif e["event"]=="pick" and e["phase"]=="held" and e["tag"]=="policy":picks[e["root"],e["arm"]]=e["pick"]
            elif e["event"]=="fit":fits[e["k"]]=e["to_w"]
        w={k:np.array(v) for k,v in fits[96].items()}
        for b in (e for e in E if e["event"]=="book"):
            r=b["root"];z=b["Z"];o=b["old_y"];ot=b["old_t"];a=b["A"];ts=b["early_t"];ys=b["Y"];n=len(ts)
            phase=b["phase"];c=summary[phase];effective=ot is not None and a!=b["old_base"]
            if n:
                c["multiple_early_sites"]+=n>1
                c["which_early_site_changes_goal_set"]+=len(set(ys))>1
                c["which_early_site_changes_signed_target"]+=len({gain(y,z) for y in ys})>1
                k="strict" if effective else "old_no_trigger" if ot is None else "old_same_as_backbone"
                c[k+"_available"]+=1;c[k+"_can_beat_old"]+=any(relation(y,o)=="gain" for y in ys)
                c[k+"_can_beat_both"]+=any(relation(y,o)=="gain" and relation(y,z)=="gain" for y in ys)
                c[k+"_can_be_hurt"]+=any(bool(o&~y) for y in ys)
            X=np.array(offers[r]).reshape(-1,34)
            for m,p in {**w,"neutral":np.zeros(7)}.items():
                pp,po,_=dist(X,p);d=by[phase][m];d["roots"]+=1
                d["earlier"]+=1.-po;d["both"]+=po*int(o==3)+sum(pj*int(y==3) for pj,y in zip(pp,ys))
                d["objective"]+=po*gain(o,z)+sum(pj*gain(y,z) for pj,y in zip(pp,ys))
                d["increment_over_old"]+=sum(pj*(gain(y,z)-gain(o,z)) for pj,y in zip(pp,ys))
                if n:
                    d["payoff_of_chosen_slot_beyond_uniform_given_same_task_advance_probability"]+=sum(pj*gain(y,z) for pj,y in zip(pp,ys))-(1.-po)*np.mean([gain(y,z) for y in ys])
            if phase!="held":continue
            def yof(pk):return ys[ts.index(pk[0])] if pk and pk[2]=="early" else o
            p,q=picks[r,"clock"],picks[r,"context"];yp,yq=yof(p),yof(q)
            c["different_pick_clock_vs_context"]+=p!=q;c["different_goals_clock_vs_context"]+=yp!=yq
            if q and q[2]=="early":
                k="strict" if effective else "old_no_trigger" if ot is None else "old_same_as_backbone"
                h=sampled[k];h["preempted"]+=1;h[relation(yq,o)]+=1;h["dual_delta"]+=int(yq==3)-int(o==3)
                if effective:
                    diff=ot-q[0];h["ticks"]+=diff
                    if relation(yq,z)=="gain" and relation(yq,o)=="gain":
                        samples.setdefault("helps_early",dict(i=i,root=r,old=ot,picked=q,base=z,old_Z=o,early_Z=yq))
                if yq&~z and z&~yq:h["trade_against_base"]+=1
    s.save(O/"timing_breakdown.json",dict(post_run_description=True,new_rollouts=0,new_training=0,support=summary,
                      fitted_vs_held=by,actual_early_split=sampled,examples=samples))
    print("held",dict(summary["held"]),"actual",dict(sampled))
if __name__=="__main__":main()
