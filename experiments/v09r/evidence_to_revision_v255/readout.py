"""Read stored actions, facts and actual interventions. Independent of the learner and simulator."""
import csv,gzip,itertools,json
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent;D=P/"run1";O=P/"analysis1"
C=json.loads((P/"contract.json").read_bytes());NAMES=C["policies"];ALL=np.arange(16)
SH=[()]+[((i,v),) for i in range(4) for v in range(2)]+[((i,v),(j,w)) for i,j in itertools.combinations(range(4),2) for v,w in itertools.product(range(2),repeat=2)]
TAB=np.array([np.zeros(16,dtype=int)]+[np.array([val*int(all((x>>i)&1==v for i,v in sh)) for x in ALL]) for sh in SH for val in range(1,5)]).T
COST=np.array([0]+[1+len(sh) for sh in SH for v in range(4)])
L,R=np.unravel_index(np.arange(133**2),(133,133));TWO=(TAB[:,L]+TAB[:,R])%5;CC=COST[L]+COST[R]
def put(p,v):
    with (O/p).open("x",encoding="utf8") as s:json.dump(v,s,indent=2,ensure_ascii=False,allow_nan=False)
def cmds(prog,x):return (-int(TAB[x,prog[0]])%5,-int(TAB[x,prog[1]])%5)
def factcheck(prow,world,cmd):
    hist,x,s,g,out,a,b=prow
    assert (a,b)==cmd
    m=(g+world[0,x]+a)%5 if s!=2 else g
    y=m if s==1 else (m+world[1,x]+b)%5
    assert out==y
    return int(m)
def fit(events,seen):
    ids=np.arange(133**2);lo=len(events)
    for i in range(len(events)-1,-1,-1):
        eid,x,s,g,y,cp,ce=events[i]
        residual=(y-g-(cp if s!=2 else 0)-(ce if s!=1 else 0))%5
        val=TWO[x,ids] if s==0 else TAB[x,(L if s==1 else R)[ids]]
        match=(val==residual)
        if eid in seen:match&=(TAB[x,L[ids]]==(seen[eid]-g-cp)%5)
        new=ids[match]
        if not len(new):break
        ids=new;lo=i
    return ids,lo
def check_snap(o,world,seed):
    z=np.array(o["out"],int);gg=(seed+3*ALL[:,None]+np.arange(3))%5
    cp=-TAB[:,o["prog"][0]];ce=-TAB[:,o["prog"][1]]
    good=np.stack([world.sum(0)+cp+ce,world[0]+cp,world[1]+ce],axis=1)
    assert z.shape==(16,3) and np.array_equal(z,(gg+good)%5)
    return z==gg
def case(path):
    with gzip.open(path,"rt",encoding="utf8") as f:h=json.load(f)
    fam=h["family"];seed=h["seed"];hold=h["holdout"];sup=h["support"];anchor=sup[0]
    rows=[];incs=[];summary={};sides=h["sides"];tot=np.zeros(7,dtype=int);evidence_checks=0
    for si,side in enumerate(sides):
        orient=side["arms"];init=np.array(side["initial"])
        for name,trajectory in orient.items():
            z=trajectory;ev=z["events"];live=z["live"];inquiry=z["inquiries"];by={v["live"]:v for v in inquiry}
            switch=live[1] if h["swapped_later"] else inquiry[0]["nomination_after"] if fam=="transient" else len(ev)
            target=init[::-1] if h["swapped_later"] else np.zeros_like(init) if fam=="transient" else init
            world=lambda i: init if i<switch else target
            reads={};read_ct=0;pr=(0,0);idx=0;nr=0;saved={};ni=0
            for ie in range(4):
                assert ev[ie][0]==ie;factcheck(ev[ie],world(ie),cmds(pr,ev[ie][1]));idx+=1
            for t,eid in enumerate(live):
                assert idx==eid==ev[idx][0];e=ev[eid];factcheck(e,world(eid),cmds(pr,e[1]));idx+=1
                was_fail=e[3]!=e[4]
                assert (t in by)==(was_fail and ni<3)
                if t not in by:
                    if t==0:saved[0]=list(pr)
                    continue
                ni+=1;inc=by[t];assert inc["trigger"]==eid;atstart=idx
                for action in inc["query"]:
                    assert action["at"]==idx;key=action["ref"]
                    if action["kind"]=="read":
                        assert key<idx and key not in reads and ev[key][2]==0
                        src=ev[key];val=(src[3]+world(key)[0,src[1]]+src[5])%5
                        assert action["value"]==val;reads[key]=int(val);read_ct+=1
                    else:
                        assert key==idx==ev[idx][0] and ev[idx][2]==0 and action["value"]==ev[idx][4]
                        factcheck(ev[idx],world(idx),cmds(pr,ev[idx][1]));idx+=1
                assert len(inc["query"])==6 and inc["nomination_after"]==idx
                d=inc["decision"];candidate=d["candidate"];assert list(pr)==d["before"]
                ids,lo=fit(ev[:idx],reads);notes=inc["fit"];j=candidate[0]*133+candidate[1]
                assert j in ids and CC[j]==CC[ids].min() and notes["oldest"]==lo and notes["compatible"]==len(ids) and notes["shortest"]==int((CC[ids]==CC[j]).sum())
                evidence_checks+=1
                changes=[False,False];seen=[False,False];restored=[False,False];reject=[False,False];pairrows=[]
                for n,(e0,e1) in enumerate(inc["pairs"]):
                    assert e0==idx and e1==idx+1
                    a,b=ev[e0],ev[e1];x=a[1];s=a[2];assert a[1:4]==b[1:4] and s==n%3 and x==inc["panel"][n//3]
                    factcheck(a,world(e0),cmds(pr,x));factcheck(b,world(e1),cmds(candidate,x));idx+=2
                    pairrows.append((a[3]==a[4],b[3]==b[4]))
                    if s!=0:
                        k=s-1
                        if TAB[x,pr[k]]!=TAB[x,candidate[k]]:
                            seen[k]=True;restored[k]|=(a[4]!=a[3] and b[4]==b[3]);reject[k]|=(b[4]!=b[3])
                assert len(inc["pairs"])==9
                nextpr=list(pr);reasons=[]
                for k in (0,1):
                    change=candidate[k]!=pr[k]
                    reason=("unchanged" if not change else "supported" if restored[k] and not reject[k] else "contradicted" if reject[k] else "no_positive_test")
                    if change and (name=="ignore_trial" or reason=="supported"):nextpr[k]=candidate[k];changes[k]=True
                    reasons.append(reason)
                assert d["trial_verdict"]==reasons and d["after"]==nextpr
                anchor_fix=(not pairrows[0][0] and pairrows[0][1])
                harms=any(a and not b for a,b in pairrows[1:3])
                incs.append(dict(family=fam,seed=seed,side=si,model=name,live=t,trigger_scope=e[2],read_slots=sum(q["kind"]=="read" for q in inc["query"]),candidates=len(ids),shortest=notes["shortest"],retained_suffix=idx-18-lo,older_excluded=lo,
                    writes=sum(changes),restored_targets=sum(v=="supported" for v in reasons),contradicted=sum(v=="contradicted" for v in reasons),unwitnessed=sum(v=="no_positive_test" for v in reasons),full_fix_local_harm=anchor_fix and harms,
                    full_fix_local_harm_rejected=anchor_fix and harms and list(pr)==nextpr))
                pr=tuple(nextpr)
                if t==0:saved[t]=list(pr)
            assert idx==z["real_operating_jobs"]==len(ev) and read_ct==z["reads"]
            assert z["first"]["prog"]==saved[0] and z["last"]["prog"]==list(pr)
            truthfirst=np.zeros_like(init) if fam=="transient" else init
            b0=check_snap(z["first"],truthfirst,seed);bf=check_snap(z["last"],target,seed)
            fields={}
            for label,b in (("first",b0),("last",bf)):
                fields.update({label+"_full":b[:,0].mean(),label+"_components":b[:,1:].mean(),label+"_all16":bool(b[:,1:].all()),label+"_heldall":bool(b[hold,1:].all()),
                            label+"_heldfull":b[hold,0].mean(),label+"_anchorboth":bool(b[anchor,1:].all())})
            p0=saved[0];s0=np.any(init!=0,axis=1);types=np.array(p0)!=0
            targets=np.any(target!=0,axis=1)
            row=dict(family=fam,seed=seed,side=si,model=name,swap=h["swapped_later"],initial_site_exact=bool(np.all(types==s0)),initial_write=bool(any(p0)),first_two=bool(all(types)),last_sites_exact=bool(np.all((np.array(pr)!=0)==targets)),both_last=bool(all(pr)),
                     live_full0=bool(ev[live[0]][3]==ev[live[0]][4]),next_full=bool(ev[live[1]][3]==ev[live[1]][4]),after_component_case=any(inc["live"]>0 and ev[inc["trigger"]][2]!=0 for inc in inquiry),
                     inquiries=len(inquiry),normal_jobs=len(ev)-18*len(inquiry),trial_jobs=18*len(inquiry),reads=read_ct,op_jobs=len(ev),**fields)
            ticks=sum(2 if e[2]==0 else 1 for e in ev);assert ticks==z["operating_ticks"];tot+=np.array([len(ev),ticks,z["eval_jobs"],z["eval_ticks"],read_ct,len(inquiry),1])
            rows.append(row)
            assert all(s[1] in sup for s in ev) and set(hold).isdisjoint(sup)
    if fam=="twins":
        a,b=sides
        for name in NAMES:
            x,y=(o["arms"][name] for o in (a,b))
            ix,iy=x["inquiries"][0],y["inquiries"][0];qx,qy=ix["query"],iy["query"]
            assert x["events"][:5]==y["events"][:5]
            diff=0
            for n,(u,v) in enumerate(zip(qx,qy),1):
                assert u["kind"]==v["kind"] and u["ref"]==v["ref"]
                if u["kind"]=="job":assert x["events"][u["ref"]]==y["events"][v["ref"]]
                if u["value"]!=v["value"]:
                    assert u["kind"]=="read";diff=n;break
            pX,pY=ix["decision"]["candidate"],iy["decision"]["candidate"]
            if not diff:assert pX==pY
            if name=="ordinary":assert not diff
            summary[name]=dict(first_distinguishing_slot=diff,distinct_proposal=pX!=pY,mirror_nomination=pX==pY[::-1] and pX!=pY,
                distinct_write=x["first"]["prog"]!=y["first"]["prog"],eligible_both=bool(rows[NAMES.index(name)]["first_all16"] and rows[4+NAMES.index(name)]["first_all16"]))
        for si,(s,cr) in enumerate(zip(sides,h["cross"])):
            own=s["arms"]["active"]["first"];pw=check_snap(cr,np.array(sides[1-si]["initial"]),seed)
            assert cr["prog"]==own["prog"] and np.array_equal(np.array(cr["out"])[:,0],np.array(own["out"])[:,0])
            tot+=np.array([0,0,cr["jobs"],cr["ticks"],0,0,0])
            row=rows[si*4];row.update(cross_full_identical=True,cross_component_diff=int(np.sum(np.any(np.asarray(own["out"])[:,1:]!=np.asarray(cr["out"])[:,1:],axis=1))),
                cross_all16=bool(pw[:,1:].all()),cross_heldall=bool(pw[hold,1:].all()),cross_components=pw[:,1:].mean())
    for side in sides:
        x,y=side["arms"]["active"],side["arms"]["ignore_trial"]
        if x["inquiries"] and y["inquiries"]:
            a,b=x["inquiries"][0],y["inquiries"][0];end=a["pairs"][-1][1]+1
            assert a["trigger"]==b["trigger"] and a["query"]==b["query"] and a["decision"]["candidate"]==b["decision"]["candidate"] and x["events"][:end]==y["events"][:end]
    return rows,incs,summary,tot,evidence_checks
def dumpcsv(fname,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (O/fname).open("x",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def main():
    from concurrent.futures import ProcessPoolExecutor
    O.mkdir();rows=[];incs=[];tw=[];cost=np.zeros(7,dtype=int);nn=0
    paths=sorted((D/"data").glob("*.gz"))
    with ProcessPoolExecutor(max_workers=6) as pool:
        for rr,ii,tt,cc,qq in pool.map(case,paths,chunksize=3):
            rows+=rr;incs+=ii;tw+=([dict(seed=rr[0]["seed"],model=k,**v) for k,v in tt.items()]);cost+=cc;nn+=qq
    dumpcsv("world.csv",rows);dumpcsv("inquiries.csv",incs);dumpcsv("twins.csv",tw)
    res={}
    for fam in C["groups"]:
        res[fam]={}
        for arm in NAMES:
            rr=[r for r in rows if r["family"]==fam and r["model"]==arm];ii=[r for r in incs if r["family"]==fam and r["model"]==arm]
            keys=[k for k in rr[0] if k not in ("family","seed","side","model","swap")]
            res[fam][arm]={"worlds":len(rr),"mean":{k:float(np.mean([r[k] for r in rr])) for k in keys},"sum":{k:sum(int(r[k]) for r in rr) for k in ("initial_write","initial_site_exact","first_all16","first_heldall","last_all16","last_heldall","next_full","after_component_case","first_two","both_last","inquiries","op_jobs","reads")},
                   "trial_sums":{k:sum(int(r[k]) for r in ii) for k in ("writes","restored_targets","contradicted","unwitnessed","full_fix_local_harm","full_fix_local_harm_rejected")}}
    put("summary.json",res)
    tsummary={a:{k:sum(int(r[k]) for r in tw if r["model"]==a) for k in ("distinct_proposal","mirror_nomination","distinct_write","eligible_both")} for a in NAMES}
    for a in NAMES:
        z=[r["first_distinguishing_slot"] for r in tw if r["model"]==a];tsummary[a]["first_distinguishing_slots_histogram"]={str(i):z.count(i) for i in range(7)}
    put("twin_evidence.json",tsummary)
    native=json.loads((D/"native.json").read_bytes());assert cost.tolist()==[native[k] for k in ("operating_jobs","operating_stage_calls","separate_eval_jobs","eval_stage_calls","paid_receipt_reads","inquiries")]+[4*native["worlds"]]
    out=dict(cases=len(paths),worlds=native["worlds"],independent_case_unit=True,read_only_cross_transfers=2*C["groups"]["twins"],nominations_checked_against_visible_suffix=nn,operating_jobs=int(cost[0]),independent_service_eval_calls=int(cost[2]),reads=int(cost[4]),stage_calls_total=int(cost[1]+cost[3]),optimizer_updates=0)
    put("audit.json",out);print(json.dumps(out))
if __name__=="__main__":main()
