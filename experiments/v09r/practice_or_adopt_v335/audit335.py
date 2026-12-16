"""Read recorded paths only: reconstruct goal masks, decisions, trial payments, retention and regrets."""
from collections import defaultdict,Counter
from pathlib import Path
from random import Random
import json,gzip,hashlib,math
import numpy as np
HERE=Path(__file__).resolve().parent;R=HERE/"run1";P=HERE.parent/"paired_timing_v334"/"run1";repo=HERE.parents[2]
C=json.loads((HERE/"contract.json").read_bytes());A=("uniform","greedy","info");EVAL=("history",*A,"value","online")
table=("base","incumbent","hold","wait","coupled",*EVAL)
scored=("history",*A,"value");proposals=("hold","wait","coupled",*scored)
def rd(p):return json.loads(p.read_bytes())
def loadlines(p):
    with gzip.open(p,"rt",encoding="utf-8") as f:yield from map(json.loads,f)
def sign(a,b):return -1 if b&~a else int(a!=b)
def sig(x,y,z):return min(sign(x,y),sign(x,z))
Y=[(j//16,j//4%4,j%4) for j in range(64)]
U=np.array([[sig(k,w,e),sig(w,k,e),sig(e,k,w)] for k,w,e in Y]);B=np.array([[0,sign(w,k),sign(e,k)] for k,w,e in Y])
groups=((0,7),(7,21),(21,31),(31,36))
def kdist(x,y,g):
    return (1+sum(s*np.mean((x[None,:,a:b]-y[:,None,a:b])**2,axis=2) for s,(a,b) in zip(g,groups)))**-2
def archived(i):
    with np.load(P/f"{i}_timing.npz") as pack:wt=pack["context"]
    data=[];w=[];c=[];offers=defaultdict(dict);n=0;rts=[]
    for q in loadlines(P/f"{i}.jsonl.gz"):
        if q["event"]=="checkpoint" and q["k"]==96:break
        if q.get("phase")!="train":continue
        if q["event"]=="offer":offers[q["root"]][q["t"]]=q
        if q["event"]=="book":
            n+=1;s=1.
            for t,ans in zip(q["early_t"],q["Y"],strict=True):
                x=offers[q["root"]][t];phi=x["phi"];p=1/(1+math.exp(-float(np.dot(phi,wt))))
                data.append([*phi,int(q["mode"]=="positive"),x["old_score"]]);w.append(s*p);s*=1-p
                c.append(16*q["Z"]+4*q["old_y"]+ans);rts.append(q["root"])
    assert n==96
    assert max(np.bincount(np.unique(rts,return_inverse=True)[1],weights=w))<=1+1.e-9
    return np.array(data),np.array(w),np.array(c)
def mask(tr):
    return int(not any(t["missed"] for t in tr) and not any(tr[-1]["remaining"]))+2*int(not any(t["damaged"] for t in tr))
def prefix(a,e,t,action):
    b=a["trace"];u=e["trace"];assert b[:t]==u[:t] and b[t]["at"]["x"]==u[t]["at"]["x"]
    assert b[t]["at"]["action"]!=action==u[t]["at"]["action"]
def stat(c,z):
    c.update(n=1,both=int(z==3),time=z&1,intact=(z>>1)&1)
def short(c):return dict(c)
def summ(v):
    return dict(n=len(v),avg=float(np.mean(v))) if v else dict(n=0,avg=None)
def ties_q(rank):return max(1,(len(rank)+3)//4)
def pairs(zs,ys):
    return dict(n=len(ys),gain=sum(sign(y,z)==1 for y,z in zip(ys,zs)),harm=sum(sign(y,z)==-1 for y,z in zip(ys,zs)),
                both_gained=sum(y==3 and z!=3 for y,z in zip(ys,zs)),both_lost=sum(y!=3 and z==3 for y,z in zip(ys,zs)))
def life(i,aa):
    X,w,c=aa[i]
    with np.load(R/f"{i}_memory.npz") as saved:state=dict(saved.items())
    ck=rd(R/f"{i}.json");center=state["center"];std=state["scale"];g=state["gamma"];prior=state["prior"]
    others=[np.bincount(ac,weights=aw,minlength=64)/aw.sum() for l,(ax,aw,ac) in enumerate(aa) if l!=i]
    assert np.allclose(prior,np.mean(others,axis=0)) and np.allclose(center,np.average(X,axis=0,weights=w))
    dev=np.sqrt(np.average((X-center)**2,axis=0,weights=w));assert np.allclose(std,np.where(dev>1.e-10,dev,1))
    x0=(X-center)/std
    for m in ("history",*A):
        assert np.allclose(state[m+"_X"][:len(X)],x0) and np.allclose(state[m+"_w"][:len(w)],w) and np.array_equal(state[m+"_c"][:len(c)],c)
    sizes={m:len(c) for m in ("history",*A)};origin=None
    paths={};choices={};req={};ans={};count=Counter();bill={m:Counter() for m in (*A,"online")}
    cost=defaultdict(Counter);practice={m:Counter() for m in A};selected={m:set() for m in A}
    selections={};calib=defaultdict(list);geo=list(g);refw=w/w.sum();curve=defaultdict(lambda:defaultdict(Counter))
    trainrows={};rank_recheck=0;forecasts=0
    def pred(m,raw):
        n=sizes[m];hist=state[m+"_X"][:n];weights=state[m+"_w"][:n];codes=state[m+"_c"][:n]
        points=(np.atleast_2d(raw)-center)/std
        h=kdist(hist,points,g)*weights
        p=prior+h@np.eye(64)[codes];N=1+h.sum(axis=1);return p/N[:,None],N
    for ix,q in enumerate(loadlines(R/f"{i}.jsonl.gz")):
        assert q["seq"]==ix;ev=q["event"];r=q.get("root");ph=q.get("phase");k=q.get("k");m=q.get("arm");tag=q.get("tag")
        key=(ph,k,m,tag,r)
        if ev=="origin":origin=q;assert q["old_rows"]==len(c)
        elif ev=="path":
            tr=q["trace"];n=len(tr);z=q["Z"];assert 0<n<=C["limits"]["horizon"] and mask(tr)==z
            assert all(s["at"]["t"]==j for j,s in enumerate(tr))
            assert key not in paths;paths[key]=q
            count.update(episodes=1,steps=n);cost[ph].update(episodes=1,steps=n)
            for arm in q["charged"]:bill[arm].update(episodes=1,steps=n)
            if ph=="curve":stat(curve[k][m],z)
        elif ev=="choice":
            assert key not in choices and key in paths;choices[key]=q
            o=q["offer"]
            if o and m in scored:
                arm="info" if m=="value" else m;p=pred(arm,o["x"])[0][0];vec=p@(B if m=="value" else U)
                assert np.allclose(vec,o["m"],rtol=1.e-8,atol=1.e-10) and o["d"]==np.argmax(vec)
                assert np.isclose(p@(U[:,2]==1),o["win"]) and np.isclose(p@(U[:,2]<0),o["harm"]);forecasts+=1
        elif ev=="credit":
            z=paths[("train",k,"shared","base",r)];assert q["steps"]==len(z["trace"])
            bill[m].update(episodes=1,steps=q["steps"])
        elif ev=="request":
            assert not any(("train",k,"shared","base",r) in paths for r in q["roots"])
            req[k]=q;nom=q["nom"];order=q["priority"];rr=[r for r in q["roots"] if str(r) in nom]
            Random(origin["seed"]*397+k).shuffle(rr);assert order==rr
            assert all(a["steps_so_far"]==a["offer"]["t"] for a in nom.values())
            n=min(3,len(order));chosen=q["chosen"]
            assert chosen["uniform"]==order[:n]
            for m in A:
                scores=q["scores"][m]
                pp,N=pred(m,X);mu=pp@U;old=mu.argmax(1)
                for r in order:
                    o=nom[str(r)]["offer"];d=scores[str(r)];p=pred(m,o["x"])[0][0];mar=p@U
                    assert d["dec"]==np.argmax(mar) and np.isclose(d["margin"],mar[2]-max(mar[:2]))
                    rho=kdist(x0,((np.array(o["x"])-center)/std)[None,:],g)[0]
                    scale=rho/(N+rho)
                    new=mu[:,None,:]+scale[:,None,None]*(U[None,:,:]-mu[:,None,:]);delta=new.max(2)-new[np.arange(len(mu)),:,old]
                    assert abs(float(refw@(delta@p))/2-d["info"])<1.e-10;rank_recheck+=1
                if m!="uniform":
                    ver=sorted(order,key=lambda r:-scores[str(r)]["info" if m=="info" else "margin"])[:n];assert chosen[m]==ver
                for r in chosen[m]:
                    assert r not in selected[m];selected[m].add(r);practice[m]["paid"]+=1;practice[m]["would_decline_E"]+=int(scores[str(r)]["dec"]!=2)
        elif ev=="answer":
            request=req[k];dec=request["nom"][str(r)]["offer"];t=dec["t"]
            base,wait,early=[paths[("train",k,a,b,r)] for a,b in (("shared","base"),("wait","policy"),("coupled","policy"))]
            assert q["triple"]==[z["Z"] for z in (base,wait,early)] and q["charged"]==[m for m in A if r in request["chosen"][m]]
            assert base["seq"]>request["seq"] and early["seq"]>request["seq"] and wait["seq"]>request["seq"]
            assert early["charged"]==wait["charged"]==q["charged"]
            assert base["trace"][t]["at"]["action"]==dec["base"];prefix(base,early,t,dec["A"])
            for a in ("wait","coupled"):
                d=choices[("train",k,a,"policy",r)]
                assert d["offer"]["x"]==dec["x"]
                if a=="wait":
                    if d["pick"]:prefix(base,wait,*d["pick"][:2])
                    else:assert base["trace"]==wait["trace"]
            ans[r]=q
            for m in q["charged"]:
                z,w1,e=q["triple"];practice[m]["E_strict_win"]+=int(sig(e,z,w1)==1);practice[m]["E_harm_K"]+=int(sign(e,z)<0)
        elif ev=="update":
            for m in A:
                rs=[r for r in req[k]["roots"] if r in req[k]["chosen"][m]];lo=sizes[m]
                for j,r0 in enumerate(rs):
                    a=req[k]["nom"][str(r0)]["offer"];z,wb,e=ans[r0]["triple"]
                    assert state[m+"_c"][lo+j]==16*z+4*wb+e and state[m+"_w"][lo+j]==1
                    assert np.allclose(state[m+"_X"][lo+j],(np.array(a["x"])-center)/std)
                sizes[m]+=len(rs)
            assert sizes==q["sizes"] and q["bill"]==bill and len({w0["episodes"] for w0 in bill.values()})==1
        elif ev=="retain":selections[m]=q["decision"]
    assert ck["counts"]==count and ck["bill"]==bill
    rb=origin["banks"];assert len(set(sum(rb.values(),[])))==sum(map(len,rb.values()))
    counts={m:Counter() for m in table};installed={m:Counter() for m in EVAL}
    meta={m:Counter() for m in proposals};members=defaultdict(list);pair={};ctx=Counter();num=0;by_out=Counter()
    for m in EVAL:
        pp=[paths["panel",None,m,"policy",r]["Z"] for r in rb["panel"]];ip=[paths["panel",None,"incumbent","policy",r]["Z"] for r in rb["panel"]]
        keep="draft" if all(not (z&~y) for z,y in zip(ip,pp)) and any(z!=y for z,y in zip(ip,pp)) else "current"
        assert ck["kept"][m]==selections[m]["role"]==keep and selections[m]["profiles"]==dict(current=ip,draft=pp)
    def get(r,m,tag="policy"):return paths["held",None,m,tag,r]
    for r in rb["held"]:
        mode=origin["modes"][str(r)];raw={m:get(r,m) for m in table}
        for m,rec in raw.items():stat(counts[m],rec["Z"])
        for m in EVAL:
            rr=get(r,m,"installed");assert rr["trace"]==raw[m if ck["kept"][m]=="draft" else "incumbent"]["trace"]
            stat(installed[m],rr["Z"])
        decs={m:choices["held",None,m,"policy",r] for m in proposals}
        o=decs["coupled"]["offer"]
        if not o:
            assert all(decs[m]["offer"] is None and raw[m]["trace"]==raw["wait"]["trace"] for m in proposals);continue
        z,w0,e=[raw[m]["Z"] for m in ("hold","wait","coupled")]
        assert raw["hold"]["trace"]==raw["base"]["trace"];prefix(raw["base"],raw["coupled"],o["t"],o["A"])
        pick=decs["wait"]["pick"]
        if pick:prefix(raw["base"],raw["wait"],*pick[:2])
        else:assert raw["base"]["trace"]==raw["wait"]["trace"]
        win=sig(e,z,w0)==1;harm=sig(e,z,w0)<0;bad=sign(e,z)<0
        num+=1;ctx[mode]+=1;by_out[str((z,w0,e))]+=1
        for m,d in decs.items():
            a=d["offer"];action=a["d"];sel=(z,w0,e)[action];mc=meta[m]
            assert a["x"]==o["x"] and (a["A"],a["t"])==(o["A"],o["t"]) and raw[m]["trace"]==raw[("hold","wait","coupled")[action]]["trace"]
            mc.update({"KWE"[action]:1});mc["strict_total"]+=win;mc["captured"]+=int(win and action==2);mc["missed"]+=int(win and action!=2)
            mc["E_loses_K"]+=bad;mc["prevented"]+=int(bad and not z&~sel);mc["chosen_loses_K"]+=int(bool(z&~sel));mc["both_on_offers"]+=int(sel==3)
            mc["E_loses_either"]+=harm;mc["chose_harmful_E"]+=int(harm and action==2)
            margins=None
            if m in scored:
                win_p,harm_p=a["win"],a["harm"];margins=a["m"][2]-max(a["m"][:2])
                calib[m].append((win,harm,win_p,harm_p))
            members[m,mode].append((z,w0,e,int(win),int(harm),action,margins))
    blind=defaultdict(Counter)
    for (m,mode),vals in members.items():
        x=np.asarray([q[:6] for q in vals],dtype=int)
        rates=np.bincount(x[:,5],minlength=3)/len(x);b=blind[m]
        b["wins"]+=float(x[:,3].sum()*rates[2]);b["harmful_E"]+=float(x[:,4].sum()*rates[2]);b["both"]+=float((x[:,:3]==3).sum(0)@rates)
        if m in scored:
            top=sorted(vals,key=lambda q:-q[-1])[:ties_q(vals)];b["q_n"]+=len(top);b["q_wins"]+=sum(q[3] for q in top);b["q_blind"]+=x[:,3].mean()*len(top)
    cal={}
    for m,rows in calib.items():
        arr=np.array(rows);cal[m]=dict(n=len(arr),obs_win=int(arr[:,0].sum()),obs_harm=int(arr[:,1].sum()),
          p_win_sum=float(arr[:,2].sum()),p_harm_sum=float(arr[:,3].sum()),win_sq=float(((arr[:,2]-arr[:,0])**2).sum()),harm_sq=float(((arr[:,3]-arr[:,1])**2).sum()))
    for j in ("incumbent","history","wait","coupled","online","uniform","greedy","info","value"):
        for m in EVAL:
            if m==j:continue
            pair[j+"->"+m]=pairs([get(r,j)["Z"] for r in rb["held"]],[get(r,m)["Z"] for r in rb["held"]])
            if j in proposals and m in proposals:
                pair[j+"->"+m]["changed_option"]=sum((lambda oa,ob:oa is not None and oa["d"]!=ob["d"])(choices["held",None,j,"policy",r]["offer"],choices["held",None,m,"policy",r]["offer"]) for r in rb["held"])
    overlap={a+"/"+b:len(selected[a]&selected[b]) for a,b in (("uniform","info"),("greedy","info"),("uniform","greedy"))}
    return dict(i=i,world=origin["world"],origin=ck["line"],archive_rows=len(c),archive_mass=float(w.sum()),gamma=geo,old_fit=[origin["calibration_before"],origin["calibration_after"]],
                held=counts,offered=num,offered_modes=ctx,triples=by_out,offered_details=meta,matched=blind,cal=cal,pairs=pair,installed=installed,kept=ck["kept"],
                candidates=sum(len(q["nom"]) for q in req.values()),practice=practice,overlap=overlap,curve=curve,bill=bill,cost=cost,counts=count,
                rank_checks=rank_recheck,forecast_checks=forecasts,online_updates=ck["ordinary_steps"])
def combine(L):
    out={}
    for f in ("held","offered_details","matched","cal","pairs","installed","practice","bill","cost"):
        z=defaultdict(Counter)
        for l in L:
            for m,row in l[f].items():z[m].update(row)
        out[f]=z
    for f in ("counts","overlap","offered_modes","triples"):
        c=Counter()
        for l in L:c.update(l[f])
        out[f]=c
    for f in ("archive_rows","archive_mass","offered","candidates","rank_checks","forecast_checks","online_updates"):out[f]=sum(l[f] for l in L)
    out["curve"]={k:{m:sum(l["curve"][k][m]["both"] for l in L) for m in (*A,"value","online")} for k in (0,2,4,6,8)}
    return out
def main():
    ex=rd(R/"exit.json");assert ex["complete"]
    for p,h in rd(R/"start.json")["inputs"].items():assert hashlib.file_digest(open(repo/p,"rb"),"sha256").hexdigest()==h
    aa=[archived(i) for i in C["lives"]];rows=[life(i,aa) for i in C["lives"]]
    z=combine(rows);assert z["counts"]==ex["counts"] and z["held"]["info"]["n"]==1536
    with (R/"audited.json").open("x",encoding="utf8") as f:json.dump(dict(summary=z,lives=rows),f,ensure_ascii=False,allow_nan=False,indent=2)
    print(json.dumps(dict(counts=z["counts"],offers=z["offered"],paid=z["practice"],held=z["held"],retained=z["installed"]),ensure_ascii=False))
if __name__=="__main__":main()
