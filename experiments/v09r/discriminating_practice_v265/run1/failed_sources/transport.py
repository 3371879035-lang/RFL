"""Factual sibling experiments; statistical evidence over explanations, never task score."""
from collections import Counter,defaultdict
from itertools import combinations
from math import log
from pathlib import Path
import json,sys
import numpy as np
HERE=Path(__file__).resolve().parent
V264=HERE.parent/"question_observation_v264"
sys.path.insert(0,str(V264))
from observe import Bank,CHASE_TERMS,evaluate,proposals,open_questions,contains_sensor
C=json.loads((HERE/"contract.json").read_bytes())
ARMS=C["arms"]
THETA=np.asarray(C["theta"])
DIRECTIONS=np.array([1,-1])
UPPER=np.triu(np.ones((3,3),bool),1)
DIFFERENT=np.logical_not(np.eye(3,dtype=bool))

def packet_catalogue(exposures):
    by=defaultdict(list)
    for e in exposures:
        if e["step"] is not None and "atoms" in e:
            by[e["parent"]].append(e)
    out=[]
    for source,rows in by.items():
        for a,b in combinations(sorted(rows,key=lambda r:r["id"]),2):
            if a["atoms"]!=b["atoms"] and a["at"]==b["at"]:
                out.append(dict(source=source,clock=a["at"],ids=[a["id"],b["id"]],
                                same_ten=a["atoms"][:10]==b["atoms"][:10]))
    return out

def initial(cards,n):
    # One public opportunity per origin, spread across real roots, favour same old readings.
    x=sorted(cards,key=lambda a:(not a["same_ten"],a["source"],a["ids"]));seen=set();out=[]
    for a in x:
        if len(out)==n:break
        if a["source"] not in seen:seen.add(a["source"]);out.append(a)
    return out

def energy(p,axes):
    return -np.sum(p*np.log(np.maximum(p,1e-300)),axis=axes)

def joint(a,b,same):
    """The two triangularly-ordered actual outcomes, sharing row uncertainty as appropriate."""
    return (a/a.sum(axis=-1,keepdims=True))[..., :,None]*(
        b[...,None,:]+same[...,None,None]*np.eye(3))/(b.sum(axis=-1)[...,None,None]+same[...,None,None])

def conditional(shift):
    return .5+shift[...,None,None]*DIRECTIONS[:,None]*(THETA[None,:]-.5)

def view(book,packets):
    keys,n,p,w=book.view();size=[book.groups[k][0] for k in keys]
    count=Counter(size);z=np.asarray([-l*log(2)-log(count[l]) for l in size])
    weights=np.broadcast_to(z[:,None,None],(len(keys),2,len(THETA))).copy()-log(2*len(THETA))
    for pack in packets:
        a,b=pack["facts"]
        if a["y"]==b["y"]:continue
        da,db=(book.pos[a["id"]],book.pos[b["id"]])
        shift=np.array([((t>>db)&1)-((t>>da)&1) for t in keys])
        q=conditional(shift)
        likelihood=q if b["y"]>a["y"] else 1-q
        weights+=np.log(likelihood)
    weight=np.exp(weights-weights.max());weight/=weight.sum()
    return keys,n,w,weight

def choose(book,vs,catalogue,method,forced=None):
    keys,n,w,wr=vs
    if forced is not None:catalogue=[forced]
    idx=np.array([[book.pos[z] for z in e["ids"]] for e in catalogue])
    a=np.array([[(k>>i)&1 for k in keys] for i in idx[:,0]])
    b=np.array([[(k>>i)&1 for k in keys] for i in idx[:,1]])
    h=np.arange(len(keys))
    p=joint(n[h,a],n[h,b],a==b)
    all_=np.sum(w[None,:,None,None]*p,axis=1)
    jmi=energy(all_,(-1,-2))-np.sum(w[None,:]*energy(p,(-1,-2)),axis=-1)
    diff=all_[:,DIFFERENT].sum(axis=-1);pred=all_[:,UPPER].sum(axis=-1)/diff
    v=conditional(b-a)
    mix=np.sum(wr[None,:,:,:]*v,axis=(1,2,3))
    clen=lambda x: -x*np.log(x)-(1-x)*np.log1p(-x)
    rmi=diff*(clen(mix)-np.sum(wr[None,:,:,:]*clen(v),axis=(1,2,3)))
    rank=jmi if method=="joint_active" else rmi
    k=max(range(len(catalogue)),key=lambda i:round(float(rank[i]),12))
    return dict(packet=catalogue[k],joint_mi=float(jmi[k]),relative_mi=float(rmi[k]),different=float(diff[k]),
                joint_direction=float(pred[k]),relative_direction=float(mix[k]),planned_family=method)

def form(book,vs,method,roots):
    keys,_,joint_weight,w=vs;option=[]
    for pos,k in enumerate(keys):
        if not k:continue
        size,program=book.groups[k]
        for mode,side in enumerate((1,0)):
            here=[r for r in book.hist if ((k>>book.pos[r["id"]])&1)==side]
            new=[r for r in here if r["y"]==2 and r["id"] in book.taken]
            support={roots.get(r["id"],r["id"]) for r in here if r["y"]==2}
            harm={roots.get(r["id"],r["id"]) for r in here if r["y"]==0}
            other_harm=any(r["y"]==0 and ((k>>book.pos[r["id"]])&1)!=side for r in book.hist)
            if new and len(support)>len(harm) and other_harm:
                strength=joint_weight[pos] if method=="joint_active" else w[pos,mode].sum()
                option.append((round(float(strength),12),len(support),-size,-pos,side,k,new))
    if not option:return None
    probability,_,_,_,side,k,new=max(option,key=lambda x:x[:-1])
    size,program=book.groups[k];proof={}
    for c in program:book.proof(c,proof)
    return dict(size=size,mask=hex(k),branch=side,aliases=sorted(program.items()),
                supports=[r["id"] for r in new],p=probability,
                proof=[[c,l,v] for c,(l,v) in sorted(proof.items())])

def run(past,warm,menu,cards,roots,receipt,method,yoked=None):
    hist=past+[f for p in warm for f in p["facts"]]
    used={p["packet"]["source"] for p in warm}
    source=[q for q in menu if roots[q["id"]] not in used]
    book=Bank(hist,source,CHASE_TERMS,True)
    acquired=list(warm);journal=[];opened=set()
    next_cards=[c for c in cards if c["source"] not in used]
    for i in range(C["new_packets"]):
        if not next_cards:break
        new=[]
        if i in C["open_at"] and len(opened)<C["new_sensors"]:
            new=proposals(book.hist,opened,min(C["open_rate"],C["new_sensors"]-len(opened)),False)
            opened.update(q["column"] for q in new);open_questions(book,new)
        forced=yoked[i]["offer"]["packet"] if yoked is not None else None
        offer=choose(book,view(book,acquired),next_cards,method,forced);offer["new_questions"]=new
        card=offer["packet"];facts=[];revisions=[]
        for k,ticket in enumerate(card["ids"]):
            before,leaders=book.ask(ticket)
            f=yoked[i]["facts"][k] if yoked is not None else receipt(ticket)
            before["update"]=book.observe(f,leaders)
            facts.append(f);revisions.append(before)
        rec=dict(offer=offer,facts=facts,observation_updates=revisions)
        acquired.append(dict(packet=card,facts=facts));journal.append(rec)
        next_cards=[c for c in next_cards if c["source"]!=card["source"]]
    vs=view(book,acquired)
    p=form(book,vs,method,roots)
    return dict(journal=journal,proposal=p,opens=sorted(opened),
                uses_sensor=bool(p and any(contains_sensor(c) for c,_ in p["aliases"]))),book,vs

def forecast(book,vs,atoms):
    keys,n,w,rw=vs;distributed=np.zeros((3,3));direct=0.
    for i,k in enumerate(keys):
        scripts=book.groups[k][1]
        bits=[(evaluate(c,atoms[0])^f,evaluate(c,atoms[1])^f) for c,f in scripts.items()] if scripts else [(0,0)]
        seen=Counter(bits)
        for (a,b),N in seen.items():
            scale=N/len(bits)
            distributed+=w[i]*scale*joint(n[i,a],n[i,b],np.asarray(a==b))
            direct+=float(np.sum(rw[i]*conditional(np.asarray(b-a))))*scale
    diff=distributed[DIFFERENT].sum()
    return dict(relative_direction=direct,joint_direction=float(distributed[UPPER].sum()/diff),different=float(diff))
