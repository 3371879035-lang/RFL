"""Post-run readout. Uses the arithmetic spec, not the simulator or learner."""
import csv,gzip,json,sys
from collections import Counter
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent;sys.path.insert(0,str(P.parent))
from readout import TAB,TWO,L,R,fit,cmds,factcheck,check_snap
C=json.loads((P/"contract.json").read_bytes());D=P/"run1";A=P/"analysis1"
def main():
    A.mkdir();rows=[];tot=Counter();matched=0
    for file in sorted((D/"data").glob("*.gz")):
        with gzip.open(file,"rt",encoding="utf8") as f:z=json.load(f)
        orig=np.array(z["original"]);repl=np.array(z["replacement"]);seed=z["seed"];hold=z["holdout"];support=z["support"]
        first=None
        for course in C["courses"]:
            now=orig[::-1] if course=="relocated" else repl if course=="replaced" else orig
            for arm in C["arms"]:
                v=z["courses"][course][arm];ev=v["events"];live=v["live"];pg=[0,0];reads={};tall=Counter()
                incs={i["t"]:i for i in v["inquiries"]};ni=0;idx=0;last_fail=None
                def check(i,program):
                    assert i==ev[i][0] and ev[i][1] in support
                    ww=(orig if i<live[1] else now)
                    if course=="one_off" and i==live[2]:
                        ww=ww.copy();ww[0,ev[i][1]]=(ww[0,ev[i][1]]+1)%5
                    return factcheck(ev[i],ww,cmds(program,ev[i][1]))
                for _ in range(4):check(idx,pg);idx+=1
                for t,i in enumerate(live):
                    assert i==idx;check(idx,pg);idx+=1;failed=ev[i][3]!=ev[i][4]
                    assert (t in incs)==(failed and ni<3)
                    if t not in incs:continue
                    ni+=1;h=incs[t];assert h["start"]==idx and h["trigger"]==i
                    isnew=ni>1;ids,lo=fit(ev[:idx],reads)
                    if isnew:assert len(ids)==h["historical_initial_count"]
                    dq=None
                    for n,q in enumerate(h["queries"]):
                        assert q["at"]==idx
                        if q["kind"]=="read":
                            ref=q["ref"];assert ref<idx and ev[ref][2]==0 and ref not in reads
                            ww=orig if ref<live[1] else now;f0=ev[ref];val=(f0[3]+ww[0,f0[1]]+f0[5])%5
                            assert q["out"]==val;reads[ref]=q["out"];continue
                        assert q["ref"]==idx;check(idx,pg);fr=ev[idx];assert q["out"]==fr[4];idx+=1
                        if isnew:
                            x,s=fr[1:3];obs=(fr[4]-fr[3]-(fr[5] if s!=2 else 0)-(fr[6] if s!=1 else 0))%5
                            vals=TWO[x,ids] if s==0 else TAB[x,(L if s==1 else R)[ids]]
                            assert q["old_before"]==len(ids);ids=ids[vals==obs];assert q["old_after"]==len(ids)
                            assert abs(sum(q["before"].values())-1)<1e-9 and abs(sum(q["after"].values())-1)<1e-9
                            if arm!="contest_random":assert abs(q["max_score"]-q["score"])<2e-12
                            if dq is None and not len(ids):dq=n+1
                    assert len(h["queries"])==6
                    if isnew:
                        tall["rechecks"]+=1;tall["rechecks_falsified_old"]+=int(dq is not None)
                        tall["reopen"]+=h["fit"]["reopens"]
                        if last_fail is None:last_fail=dict(first_new_probe_falsifying_old=dq,live=t)
                    before=h["decision"]["before"];ca=h["decision"]["candidate"];after=h["decision"]["after"]
                    assert pg==before and len(h["pairs"])==9
                    for n,(a,b) in enumerate(h["pairs"]):
                        assert a==idx and b==idx+1 and ev[a][1:4]==ev[b][1:4] and ev[a][1]==h["panel"][n//3] and ev[a][2]==n%3
                        check(a,pg);check(b,ca);idx+=2
                    recon=list(pg)
                    for k in (0,1):
                        ee=[(ev[a],ev[b]) for a,b in h["pairs"] if ev[a][2]==k+1 and TAB[ev[a][1],pg[k]]!=TAB[ev[a][1],ca[k]]]
                        witness=any(e[3]!=e[4] and v1[3]==v1[4] for e,v1 in ee);bad=any(v1[3]!=v1[4] for _,v1 in ee)
                        if ca[k]!=pg[k] and witness and not bad:recon[k]=ca[k]
                    assert recon==after
                    if isnew:tall["post_changes"]+=sum(x!=y for x,y in zip(pg,after))
                    pg=list(after)
                    if t==0:
                        assert v["first"]["prog"]==pg
                        prefix=(ev[:idx],h,pg)
                        if first is None:first=prefix
                        else:assert prefix==first;matched+=1
                assert idx==len(ev)==v["jobs"] and v["last"]["prog"]==pg and len(reads)==v["reads"]
                init=check_snap(v["first"],orig,seed);last=check_snap(v["last"],now,seed)
                jobs=len(ev);st=sum(1+(e[2]==0) for e in ev);assert st==v["stages"]
                for k,val in {"operating_jobs":jobs,"operating_stages":st,"receipt_reads":len(reads),"inquiries":ni,
                              "eval_jobs":v["first"]["jobs"]+v["last"]["jobs"],"eval_stages":v["first"]["ticks"]+v["last"]["ticks"]}.items():tot[k]+=val
                rows.append(dict(seed=seed,course=course,arm=arm,first_all=int(init[:,1:].all()),last_all=int(last[:,1:].all()),heldout_all=int(last[hold,1:].all()),last_full=int(last[:,0].all()),
                    individual_targets_met=int(last[:,1:].sum()),ever_changed_later=int(tall["post_changes"]>0),first_saved_equals_final=int(v["first"]["prog"]==pg),rechecks=tall["rechecks"],
                    any_old_falsified=int(tall["rechecks_falsified_old"]>0),post_changes=tall["post_changes"],reopen=tall["reopen"],jobs=jobs,stages=st,reads=len(reads),actual_failed_jobs=sum(e[3]!=e[4] for e in ev)))
    with (A/"case.csv").open("x",encoding="utf8",newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    out={}
    for course in C["courses"]:
        out[course]={}
        for arm in C["arms"]:
            rr=[r for r in rows if (r["course"],r["arm"])==(course,arm)]
            out[course][arm]={k:sum(r[k] for r in rr) for k in rr[0] if k not in ("seed","course","arm")}
    native=json.loads((D/"native.json").read_bytes());assert len(rows)==native["streams"] and all(native[k]==v for k,v in tot.items())
    assert matched==15*C["n"]
    with (A/"summary.json").open("x",encoding="utf8") as fp:json.dump(out,fp,indent=2)
    with (A/"receipt.json").open("x",encoding="utf8") as fp:json.dump(dict(totals=tot,recorded_world_streams=len(rows),matching_within_seed_first_histories=matched,optimizer_steps=0),fp,indent=2)
    for k,arms in out.items():
        print(k,'   [last all, heldout all, first==final, cases genuinely eliminating original H, rechecks, jobs]')
        for n,d in arms.items():print(n,[d[f] for f in ("last_all","heldout_all","first_saved_equals_final","any_old_falsified","rechecks","jobs")])
if __name__=="__main__":main()
