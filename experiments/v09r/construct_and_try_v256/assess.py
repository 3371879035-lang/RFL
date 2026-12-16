"""Offline readout. Computes finite-data identifiability by an independent exhaustive check.
No model, network, or environment imports and no new interaction."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from itertools import combinations,product
from pathlib import Path
import csv,gzip,json
import numpy as np
P=Path(__file__).resolve().parent;D=P/"run1";O=P/"analysis1"
C=json.loads((P/"contract.json").read_bytes())
SH=[()]+[((i,k),) for i in range(4) for k in (0,1)]+[((i,k),(j,l)) for i,j in combinations(range(4),2) for k,l in product((0,1),repeat=2)]
TAB=np.array([[0]*16]+[[v*int(all(((x>>i)&1)==k for i,k in sh)) for x in range(16)] for sh in SH for v in (1,2,3,4)],dtype=np.int8)
COST=np.array([0]+[1+len(sh) for sh in SH for v in range(4)])
def tint(x):return tuple(map(int,x))
def rv(e):
    i,x,s,g,o,cp,ce,p,u=e
    return (o-g-(cp if s!=2 else 0)-(ce if s!=1 else 0))%5
def mode(arm):return "closed" if arm=="closed_whole" else "exact" if arm=="exact_whole" else "grow"
class View:
    def __init__(self,arm):
        self.arm=arm;self.data=[[{} for x in range(16)] for j in (0,1)];self.count=np.zeros((2,16),int);self.cache=[None,None]
    def feed(self,e):
        i,x,s=e[:3]
        if s:
            self.count[s-1,x]+=1;z=self.data[s-1][x];r=rv(e)
            if r not in z:z[r]=i;self.cache[s-1]=None
    def spec(self,j):
        if self.cache[j] is not None:return self.cache[j]
        z=self.data[j];cells={x:next(iter(rs.items())) for x,rs in enumerate(z) if len(rs)==1};blocked=[x for x in range(16) if len(z[x])>1]
        xs=list(cells);v=np.array([cells[x][0] for x in xs]);errs=(TAB[:,xs]!=v[None,:]).sum(1)
        m=int(errs.min());h=np.flatnonzero(errs==m);h=h[COST[h]==COST[h].min()];old=TAB[h,:].copy();old[:,blocked]=-1
        if self.arm=="closed" or m<2:kind,ids,vals="old",list(map(int,h)),old
        else:
            maps={}
            for mask in (range(16) if self.arm=="grow" else (15,)):
                keys={};ok=True
                for x,(value,i) in cells.items():
                    b=x&mask
                    if b in keys and keys[b]!=value:ok=False;break
                    keys[b]=value
                if ok:maps[mask]=keys
            ids=sorted([u for u in maps if not any(t!=u and (u&t)==t for t in maps)],key=lambda u:(u.bit_count(),u))
            vals=np.array([[maps[t].get(x&t,-1) for x in range(16)] for t in ids],dtype=np.int8)
            vals[:,blocked]=-1;kind="exact" if self.arm=="exact" else "built"
        o=dict(kind=kind,ids=ids,vals=vals,old=old,m=m,blocked=blocked,cells=cells);self.cache[j]=o;return o
    def choices(self,sup,used,rand,old):
        options=[];scores=[];fr=[]
        for j in (0,1):
            p=self.spec(j)["old" if old else "vals"]
            freq=np.stack([(p==i).sum(0) for i in range(5)]).astype(float)
            freq+=((p<0).sum(0)[None,:]/5);freq/=len(p);gini=np.round(1.-(freq**2).sum(0),10)
            for x in sup:
                if (j,x) not in used:options.append((j,x));scores.append(gini[x]);fr.append(self.count[j,x])
        top=max(scores)
        ii=([i for i,s in enumerate(scores) if s>0] if rand and top>0 else [i for i,s in enumerate(scores) if s==top])
        if not (rand and top>0):
            least=min(fr[i] for i in ii);ii=[i for i in ii if fr[i]==least]
        return set(options[i] for i in ii),dict(zip(options,scores))
def precheck(s,x,logged):
    assert (logged["kind"],logged["m"],logged["codes"],logged["residual"])==(s["kind"],s["m"],s["ids"],s["vals"][:,x].tolist())
def compilecheck(s,d,prev,events,j):
    assert (s["kind"],s["m"],s["ids"],s["blocked"])==(d["kind"],d["old_min_distinct_misses"],d["alternatives"],d["conflicts"])
    assert {x:(r,i) for x,r,i in d["cells"]}==s["cells"]
    v=s["vals"][s["ids"].index(d["code"])];out=np.where(v>=0,v,prev)
    if d["kind"]!="old":
        for key,x,r,i in d["rows"]:
            assert s["cells"][x]==(r,i) and key==x&d["code"] and events[i][2]==j+1 and rv(events[i])==r
        assert {r[0] for r in d["rows"]}=={x&d["code"] for x in s["cells"]}
    if d["kind"]=="built":
        chain=[0]
        for i1,i2,diff,before,after in d["witness_growth"]:
            a,b=events[i1],events[i2];assert before==chain and i1<i2 and a[2]==b[2]==j+1 and a[1]^b[1]==diff and rv(a)!=rv(b)
            pool=set()
            for m in chain:
                if m&diff:pool.add(m)
                else:pool.update(m|(1<<k) for k in range(4) if diff&(1<<k))
            assert set(after)=={m for m in pool if not any(k!=m and k&m==k for k in pool)}
            chain=after
        assert chain==s["ids"]
    return out
def read(path):
    with gzip.open(path,"rt",encoding="utf8") as f:z=json.load(f)
    seed=z["seed"];fam=z["family"];sup=z["contexts"][:12];held=z["contexts"][12:];h=np.array(z["external_plant"])
    assert len(set(sup+held))==16
    out=[];cases=[];nominations=probes=st=external=evalst=total=0
    for arm,stream in z["arms"].items():
        ev=stream["events"];incs=stream["investigations"];live=stream["live"];pr=np.array(stream["programs"],dtype=int);M=View(mode(arm))
        gg=np.fromfunction(lambda u,x,s:(seed+3*x+s+u)%5,(2,16,3),dtype=int)
        results=[]
        for i,prog in enumerate(pr):
            residual=h-prog[None,:,:]
            expected=(gg+np.stack((residual.sum(1),residual[:,0,:],residual[:,1,:]),2))%5
            a=np.array(stream["external"][i]);assert np.array_equal(a,expected);results.append(a==gg)
        rs=np.stack(results);start=rs[0];end=rs[stream["last"]]
        it=0;running=0;count=Counter();constraint_example=None;local_example=None;final_provenance=[None,None]
        def feed(pid):
            nonlocal it
            e=ev[it];i,x,s,g,b,cp,ce,p,u=e;assert i==it and p==pid and x in sup
            xcmd=(-pr[p,:,x])%5;assert (cp,ce)==tuple(xcmd)
            expected=(g+(h[u,0,x]+cp if s!=2 else 0)+(h[u,1,x]+ce if s!=1 else 0))%5
            assert b==expected;M.feed(e);it+=1;return e
        for i in range(8):feed(running)
        by={i["t"]:i for i in incs};cnt=0
        for t,eid in enumerate(live):
            assert it==eid;e=feed(running);fail=e[3]!=e[4]
            assert (t in by)==(fail and cnt<4)
            if t not in by:continue
            cnt+=1;d=by[t];assert d["before"]==running and d["trigger"]==eid
            used=set();nd=Counter();pred_trace=[]
            for q in d["queries"]:
                assert it==q["ref"];a=ev[it];x=a[1];j=a[2]-1;choice=(j,x);sp=M.spec(j);precheck(sp,x,q["pre"])
                eligible,scores=M.choices(sup,used,arm=="grow_random_whole",False);closed,_=M.choices(sup,used,False,True)
                assert choice in eligible and abs(q["dis"]-scores[choice])<1e-9 and tuple(q["closed_same_history"]) in closed
                if arm=="closed_whole":assert tuple(q["closed_same_history"])==choice
                old_min=sp["m"];v=sp["vals"][:,x];known=v>=0;res=rv(a)
                if sp["kind"]=="built":
                    nd["built_probes"]+=1
                    nd["proved_new_query"]+=choice not in closed
                    nd["changed_from_tied_closed"]+=tuple(q["closed_same_history"])!=choice
                    nd["testable_probes"]+=bool(known.any())
                    nd["any_refutation"]+=bool(((v!=res)&known).any())
                    nd["all_testable_refuted"]+=bool(known.all() and (v!=res).all())
                    nd["all_abstain"]+=not known.any()
                    nd["some_supported"]+=bool((v==res).any())
                feed(running);new=M.spec(j);precheck(new,x,q["post"])
                if sp["kind"]=="built" or new["kind"]=="built":
                    pred_trace.append(dict(ref=a[0],x=x,stage=j,actual_residual=res,pre=q["pre"],post=q["post"],not_eligible_for_closed=choice not in closed))
                used.add(choice)
            desc=d["descriptions"];pid=d["proposal"];bid=d["before"];qid=d["selected"];aid=d["after"]
            for j in (0,1):
                v=compilecheck(M.spec(j),desc[j],pr[bid,j],ev,j);assert np.array_equal(v,pr[pid,j])
            assert len(d["queries"])==8
            def checkpairs(lst,panel,a,b):
                pp=[]
                for n,(ia,ib) in enumerate(lst):
                    assert ia==it and ib==it+1;a0=feed(a);b0=feed(b)
                    assert a0[1:4]==b0[1:4] and a0[8]==b0[8] and a0[2]==n%3 and a0[1]==panel[n//3]
                    pp.append((a0,b0))
                assert len(pp)==9 and len(set(panel))==3
                return pp
            pp=checkpairs(d["local_pairs"],d["local_panel"],bid,pid);qprev=pr[bid].copy()
            for j in (0,1):
                diff=not np.array_equal(qprev[j],pr[pid,j]);imp=no=False
                for a0,b0 in pp:
                    if a0[2]!=j+1 or qprev[j,a0[1]]==pr[pid,j,a0[1]]:continue
                    imp|=(a0[3]!=a0[4] and b0[3]==b0[4]);no|=b0[3]!=b0[4]
                why="unchanged" if not diff else "supported" if imp and not no else "contradicted" if no else "unwitnessed"
                assert d["parts"][j]==why
                if why=="supported":qprev[j]=pr[pid,j]
            assert np.array_equal(qprev,pr[qid]) and qid==d["tested"]
            w=checkpairs(d["whole_pairs"],d["whole_panel"],bid,qid)
            yes=[a[0] for a,b in w if a[3]!=a[4] and b[3]==b[4]]
            no=[a[0] for a,b in w if a[3]==a[4] and b[3]!=b[4]]
            why="unchanged" if bid==qid else "counterexample" if no else "supported" if yes else "unwitnessed"
            assert d["restored"]==yes and d["new_failures"]==no and why==d["verdict"]
            assert aid==(qid if why=="supported" or arm=="grow_parts" else bid)
            sub=qid!=bid and qid!=pid
            novelty=[j for j in (0,1) if desc[j]["kind"]=="built"]
            larger=[int(desc[j]["code"]).bit_count() for j in novelty]
            written=aid!=bid
            truthfix=(~rs[bid])&rs[qid];truthharm=rs[bid]&~rs[qid]
            for j in (0,1):
                if written and not np.array_equal(pr[aid,j],pr[bid,j]):final_provenance[j]=(desc[j],bid,aid)
            irow=dict(family=fam,seed=seed,arm=arm,t=t,trigger=eid,built_nomination=int(bool(novelty)),max_built_bits=max(larger,default=-1),
                non_old_proposed=int(any(not np.any((TAB==pr[pid,j]).all(1)) for j in (0,1))),
                contested_nomination=int(any(dd["conflicts"] for dd in desc)),selected_change=int(qid!=bid),partial=int(sub),written=int(written),
                blocked=int(qid!=bid and not written),would_veto=int(why in ("counterexample","unwitnessed")),
                new_full_failure=sum(ev[i][2]==0 for i in no),new_component_failure=sum(ev[i][2]!=0 for i in no),repairs=len(yes),
                held_fixes=int(truthfix[:,held].sum()),held_harms=int(truthharm[:,held].sum()),all_fixes=int(truthfix.sum()),all_harms=int(truthharm.sum()),
                held_net=int(truthfix[:,held].sum()-truthharm[:,held].sum()),verdict=why,**{k:int(nd[k]) for k in ('built_probes','proved_new_query','changed_from_tied_closed','testable_probes','any_refutation','all_testable_refuted','some_supported','all_abstain')})
            out.append(irow)
            count["changes"]+=written;count["built"]+=bool(novelty);count["new_money"]+=nd["proved_new_query"];count["refutes"]+=nd["any_refutation"];count["rejected"]+=irow["blocked"]
            count["nonold_writes"]+=written and any(not np.any((TAB==pr[aid,j]).all(1)) for j in (0,1))
            count["known_contradiction"]+=irow["contested_nomination"]
            nominations+=2;probes+=8;running=aid
        assert running==stream["last"] and it==len(ev)==stream["operating_jobs"] and stream["actual_writes"]==count["changes"]
        ticks=sum(1+(e[2]==0) for e in ev);assert ticks==stream["operating_stages"] and len(pr)*96==stream["eval_jobs"] and len(pr)*128==stream["eval_stages"]
        total+=it;st+=ticks;external+=len(pr)*96;evalst+=len(pr)*128
        eligible=correct=repair=bad=0
        for j,rr in enumerate(final_provenance):
            if rr is None:continue
            spec,bid,aid=rr
            if spec["kind"]!="built":continue
            for x in held:
                if not any(q[0]==(x&spec["code"]) for q in spec["rows"]):continue
                eligible+=1;correct+=int(end[:,x,j+1].all());repair+=int((~rs[bid,:,x,j+1]&end[:,x,j+1]).any());bad+=int((rs[bid,:,x,j+1]&~end[:,x,j+1]).any())
        cases.append(dict(family=fam,seed=seed,arm=arm,table_arity=z["meta"].get("drawn_arity",""),incidents=cnt,writes=count["changes"],blocked=count["rejected"],
            ever_built=int(count["built"]>0),ever_test_falsified=int(count["refutes"]>0),ever_different_probe=int(count["new_money"]>0),
            ever_nonold_write=int(count["nonold_writes"]>0),ever_contested=int(count["known_contradiction"]>0),unique_programs=len(pr),jobs=len(ev),failed_jobs=sum(e[3]!=e[4] for e in ev),
            last_all=int(end.all()),last_held_all=int(end[:,held].all()),held_correct=int(end[:,held].sum()),held_correct_initial=int(start[:,held].sum()),
            held_eligible_constructed=eligible,held_supported_correct=correct,held_real_fixes=repair,held_real_harms=bad))
    A=z["arms"]["grow_whole"];B=z["arms"]["grow_parts"];div=0
    for x,y in zip(A["investigations"],B["investigations"]):
        assert {k:v for k,v in x.items() if k not in ("after","shadow_verdict_ignored")}=={k:v for k,v in y.items() if k not in ("after","shadow_verdict_ignored")}
        end=x["whole_pairs"][-1][1]+1;assert A["events"][:end]==B["events"][:end]
        if x["after"]!=y["after"]:div=1;break
    if not div:assert A["events"]==B["events"] and A["last"]==B["last"]
    for ca in cases:ca["exact_common_evidence_first_veto_divergence"]=div
    return out,cases,[nominations,probes,total,st,external,evalst]
def main():
    O.mkdir();rr=[];cc=[];q=np.zeros(6,int)
    paths=sorted((D/"data").glob("*.json.gz"))
    with ProcessPoolExecutor(max_workers=6) as pool:
        for r,c,n in pool.map(read,paths,chunksize=2):rr+=r;cc+=c;q+=n
    def save(n,rows):
        with (O/n).open("x",encoding="utf8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    save("inquiries.csv",rr);save("cases.csv",cc)
    summary={}
    for fam in C["families"]:
        summary[fam]={}
        for arm in C["arms"]:
            a=[v for v in cc if v["family"]==fam and v["arm"]==arm];b=[v for v in rr if v["family"]==fam and v["arm"]==arm]
            sc={k:sum(x[k] for x in a) for k in a[0] if k not in ("family","seed","arm","table_arity")}
            si={k:sum(x[k] for x in b) for k in ("built_probes","proved_new_query","testable_probes","any_refutation","all_testable_refuted","some_supported","partial","new_full_failure")}
            si.update(partial_with_whole_counterexample=sum(x["partial"] and x["verdict"]=="counterexample" for x in b),
                veto_counterexample=sum(x["verdict"]=="counterexample" for x in b),veto_no_witness=sum(x["verdict"]=="unwitnessed" for x in b),
                accepted_with_unseen_regression=sum(x["written"] and x["held_harms"]>0 for x in b),
                rejected_with_unseen_net_gain=sum(x["blocked"] and x["held_net"]>0 for x in b))
            summary[fam][arm]=dict(worlds=len(a),case_sums=sc,incident_sums=si)
    native=json.loads((D/"native.json").read_bytes())
    assert len(paths)==native["worlds"] and len(cc)==native["streams"] and len(rr)==native["investigations"]
    assert q[2:].tolist()==[native[k] for k in ("operating_jobs","operating_stages","external_jobs","external_stages")]
    assert sum(x["written"] for x in rr)==native["actual_writes"]
    with (O/"summary.json").open("x",encoding="utf8") as f:json.dump(summary,f,indent=2)
    report=dict(reconstructed_stage_nominations=int(q[0]),chronological_pre_post_probes=int(q[1]),worlds=len(paths),streams=len(cc),operating_jobs=int(q[2]),whole_tested_exact_candidates=len(rr),writes=native["actual_writes"],external_jobs=int(q[4]))
    with (O/"checks.json").open("x",encoding="utf8") as f:json.dump(report,f,indent=2)
    print(json.dumps(report))
if __name__=="__main__":main()
