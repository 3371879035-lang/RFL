"""User-readable paired tables and exact contributions of paid information, not new experiments."""
from pathlib import Path
import csv,gzip,json
import numpy as np
from audit335 import R,rd,loadlines,U,kdist,sign,groups
def write(name,rows):
    with (R/name).open("x",encoding="utf-8-sig",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
def main():
    total=rd(R/"audited.json")["summary"]; rows=[]
    for m,q in total["held"].items():
        s=total["offered_details"].get(m,{})
        rows.append(dict(policy=m,held=q["n"],both=q["both"],timely=q["time"],intact=q["intact"],
           K=s.get("K"),W=s.get("W"),E=s.get("E"),strict_E_captured=s.get("captured"),strict_E_missed=s.get("missed"),
           harm_vs_K_avoided=s.get("prevented"),all_chosen_harm_vs_K=s.get("chosen_loses_K"),
           same_rate_expected_strict=total["matched"].get(m,{}).get("wins"),installed_both=total["installed"].get(m,{}).get("both")))
    write("comparison.csv",rows);tasks=[];examples={};counts={}
    for i in range(8):
        mem=np.load(R/f"{i}_memory.npz");geom=mem["gamma"];center=mem["center"];scale=mem["scale"]
        opts={};outcomes={};Train={};paid=[];phases={}
        for q in loadlines(R/f"{i}.jsonl.gz"):
            event=q["event"];r=q.get("root");m=q.get("arm")
            if event=="origin":mode=q["modes"];seed=q["seed"];world=q["world"]
            if event=="request":
                Train.update({int(rr):(q["k"],o["offer"]) for rr,o in q["nom"].items()})
            if event=="answer" and "info" in q["charged"]:paid.append((r,q["triple"]))
            if q.get("phase")=="held" and q["tag"]=="policy":
                if event=="choice" and q["offer"]: opts[r,m]=q["offer"]
                if event=="path":
                    outcomes[r,m]=q["Z"]
                    if m=="hold":phases[r]=[t["at"]["x"] for t in q["trace"]]
        hx=mem["history_X"];hw=mem["history_w"];fx=mem["info_X"][len(hx):];c=mem["info_c"][len(hx):]
        assert len(paid)==len(c)
        for (r,m),o in opts.items():
            if m!="info":continue
            prev=opts[r,"history"];od,nd=prev["d"],o["d"];K,W,E=(outcomes[r,m] for m in ("hold","wait","coupled"))
            row=dict(source=i,world=world,root=r,clock=mode[str(r)],tick=o["t"],bound=o["A"],base=o["base"],K_mask=K,W_mask=W,E_mask=E,
                     archive="KWE"[od],after_practice="KWE"[nd],archive_result=outcomes[r,"history"],executed_result=outcomes[r,"info"],
                     early_strict_win=int(U[16*K+4*W+E,2]==1),p_win=o["win"],p_harm=o["harm"])
            tasks.append(row)
            if od==nd:continue
            x=((np.array(o["x"])-center)/scale)[None,:];hn=1+float(kdist(hx,x,geom)[0]@hw);h=kdist(fx,x,geom)[0];den=hn+sum(h)
            carry=(prev["m"][nd]-prev["m"][od])*hn/den
            delta=h*(U[c,nd]-U[c,od])/den
            actual=o["m"][nd]-o["m"][od];assert abs(carry+sum(delta)-actual)<1.e-9
            how=sign(row["executed_result"],row["archive_result"])
            kind={1:"improved",-1:"harmed",0:"same"}[how]
            counts[kind]=counts.get(kind,0)+1
            if kind not in examples:
                order=np.argsort(-abs(delta))
                ju=[]
                for j in order[:3]:
                    pr,tgt=paid[j];batch,question=Train[pr]
                    ju.append(dict(batch=batch,root=pr,tick=question["t"],A=question["A"],KWE=tgt,similarity=float(h[j]),margin_contribution=float(delta[j])))
                examples[kind]=dict(**row,visible=phases[r][o["t"]],old_means=prev["m"],new_means=o["m"],historical_margin_after_normalization=carry,
                    sum_of_all_new_practice_contributions=float(sum(delta)),new_margin=actual,largest_measured_contributors=ju)
    write("held_nominations.csv",tasks)
    with (R/"changed_judgments.json").open("x",encoding="utf8") as f:json.dump(dict(changed=counts,examples=examples),f,ensure_ascii=False,indent=2)
if __name__=="__main__":main()
