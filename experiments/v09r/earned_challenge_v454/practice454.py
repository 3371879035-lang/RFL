"""All query, confirmation, and future labels are ordinary executions of whole programs."""
from model454 import *
import gzip
def runfork(E,t,acts,note,ct,role):
    r,row=E.trial(t,acts);note(role,[t,w.compact_receipt(r,row)])
    ct[role+'_programs']+=len(row);ct[role+'_physical_steps']+=r['steps']+sum(len(u['sub']) for u in row.values())
    y={n:int(p.dy(r,row,E.g.g,E.F,n)) for n in row}
    c={n:int(p.price(r,row,E.F,n)) for n in row}
    return row,y,c
def sense(E,n,q,fork):
    row,y,c=fork
    return 5*local(E,n,row[E.F],row[q])+y[q]+2
def certs(E,acts,conf):
    return {n:(sum(f[1][n] for f in conf),sum(f[2][n] for f in conf) if n!=E.F else 0) for n in acts}
def seal(F,spent,rec,cert,q,n):
    sg,fc=cert[n];bill=spent+(0 if q<0 else rec[2][q]);cost=bill+fc
    assert cost<=BUD
    return [q,n,n if sg>0 else F,bill,cost,sg]
def training(E,spent,h,x,mu,b,o,m0,phase,reader,bid,rng,note,ct):
    ids=E.ids;F=E.F;tab,v= (tables(reader,E,x,h,b,o,spent) if phase=='bidder' else (None,None))
    extra=[]
    if phase=='bidder':
        val,front=bids(bid,E,x,h,b,o,v)
        extra=uniq([ids[val[:,j].argmax()] for j in range(3)]+[ids[front.argmax()]])
    # Stratification happens before any new receipt. Keep most slots for randomized coverage.
    raw=uniq([F,b,o,*extra,*rng.permutation(ids[ids>=16])[:5],*rng.permutation(ids[(ids<16)&(ids!=F)])[:4]])
    queries=uniq([o,*[a for a in raw if a!=F]]);asks=raw
    note('pre454',[F,b,o,spent,raw,queries,extra,tab[:,[E.pos[a] for a in raw]].tolist() if tab is not None else None])
    readings=[runfork(E,t,queries,note,ct,'scout') for t in (101,102)]
    c=[[runfork(E,t,asks,note,ct,'verify') for t in range(130+j*4,134+j*4)] for j in (0,1)]
    cq=[certs(E,asks,r) for r in c]
    future=[runfork(E,t,asks,note,ct,'future') for t in range(400,416)]
    ys={a:np.array([u[1][a] for u in future],'i1') for a in asks};out=[]
    for a in raw:
        i=E.pos[a];sa=np.array([[sense(E,a,q,rr) for rr in readings] for q in (a,o)],'i1')
        row=dict(h=h.astype('f2'),x=x[i].astype('f2'),xb=x[E.pos[b]].astype('f2'),xo=x[E.pos[o]].astype('f2'),a=a,b=b,o=o,F=F,spent=spent,prior=mu[i],sy=sa)
        gate=np.array([[cc[n][0]>0 for n in (a,b)] for cc in cq]);verify=np.array([[cc[n][1] for n in (a,b)] for cc in cq],'i2')
        if phase=='reader':row.update(y=np.stack((ys[a],ys[b])),gate=gate,verify=verify)
        else:
            diff=[];enc=[]
            for l,rr in enumerate(readings):
                cc=cq[l];baseline=seal(F,spent,rr,cc,-1,b)
                yb=ys[baseline[2]]*(1-baseline[4]/BUD)
                pred=[(-1,a),(a,int(tab[0,i,sa[0,l]])),(o,int(tab[1,i,sa[1,l]]))]
                ds=[];verify_routes=[]
                for q,n in pred:
                    s=seal(F,spent,rr,cc,q,n);ds.append(ys[s[2]]*(1-s[4]/BUD)-yb);verify_routes.append(s)
                diff.append(ds);enc.append(verify_routes)
            d=np.array(diff);half=ys[a].reshape(2,-1).sum(1)
            target=np.r_[np.stack([d.clip(0).mean((0,2)),(-d).clip(0).mean((0,2))],1).ravel()/4,
                          gate[:,0].mean()*np.all(half>0),gate[:,0].mean()*np.all(half<0)]
            row.update(v=v[i],target=target.astype('f4'),y=np.stack((ys[a],ys[b])),gate=gate,verify=verify,real=np.array(enc,'i2'))
        out.append(row)
    ct['candidate_rows']+=len(out);return out
def field(E,P,st,spent,first,h,x,mu,b,o,m0,reader,bid,rng,note,ct):
    F=E.F;ids=E.ids;tab,v=tables(reader,E,x,h,b,o,spent);val,fr=bids(bid,E,x,h,b,o,v)
    stype,a=decision(E,val,1);otype,oa=decision(E,val,2)
    d=int(ids[val[:,0].argmax()]);best=int(ids[val[:,1].argmax()])
    under=np.flatnonzero((ids>=16)&(mu<0))
    picks=[int(ids[under[fr[under].argmax()]]),int(ids[under[mu[under].argmax()]]),int(ids[rng.choice(under)])] if len(under) else [F]*3
    oldq=int(P.question(st,'full')[0])
    queries=uniq([q for q in (a if stype else -1,o if (otype or stype) else -1,best,m0['q'] if m0['buy'] else -1,oldq) if q>=0])
    note('plan454',dict(F=F,ids=ids,rules=[E.ps[int(n)] for n in ids],base=b,ordinary=o,first=first,spent=spent,raw=mu,order=fr,values=np.where(np.isfinite(val),val,-999),tables=tab,
        self=[stype,a],practice=[otype,oa],direct=d,forced=best,under=picks,under_n=len(under),q453=m0['q'] if m0['buy'] else -1,planned453=m0['table'],q451=oldq))
    rr=runfork(E,101,queries,note,ct,'scout')
    def route(t,a,unread=False):
        if not t:return (-1,a)
        q=a if t==1 else o;s=NO if unread else sense(E,a,q,rr);return (q,int(tab[t-1,E.pos[a],s]))
    if m0['buy']:
        q=m0['q'];gobs=5*w.visible(rr[0][F],rr[0][q])+rr[1][q]+2;legacy=(q,int(m0['table'][gobs]))
    else:legacy=(-1,b)
    original=P.ask(st,oldq) if oldq>=0 else st;oldnom=int(P.view(original)['nom'])
    pol=[route(stype,a),route(otype,oa),route(2 if stype else 0,a),route(stype,a,True),(-1,d),route(1,best),route(1,best,True),legacy,(oldq,oldnom),(-1,b),*[(-1,j) for j in picks]]
    note('nominated454',pol)
    nom=uniq([F,*[n for q,n in pol]])
    conf=[runfork(E,t,nom,note,ct,'verify') for t in range(130,134)]
    cc=certs(E,nom,conf);policy=np.array([seal(F,spent,rr,cc,q,n) for q,n in pol],'i2')
    # The genuine V451 can stop its confirmation early; do not replace it by our four-check gate.
    oo=P.seal(original,oldnom);used=int(oo[4]);assert policy[8,3]==oo[3]
    assert sum(ff[1][oldnom] for ff in conf[:used])==oo[5] and oo[2]==oo[3]+sum(ff[2][oldnom] for ff in conf[:used])
    policy[8]=[oldq,oldnom,int(oo[1]),int(oo[3]),int(oo[2]),int(oo[5])]
    note('sealed454',policy)
    actual=uniq([*nom,*policy[:,2]]);fut=[runfork(E,t,actual,note,ct,'future') for t in range(270,302)]
    ys={j:np.asarray([k[1][j] for k in fut],'i1') for j in actual}
    # Only public observations were used to fix the entire table. Log falsifiable signatures and their earned effects.
    return [dict(F=F,b=b,o=o,first=first,spent=spent,nmenu=len(ids),under=len(under),self_type=stype,self_a=a,ordinary_type=otype,ordinary_a=oa,forced=best,
          obs=sense(E,best,best,rr),self_obs=sense(E,a,a,rr) if stype else -1,forced_possible=len(set(tab[0,E.pos[best],:NO])),self_possible=len(set(tab[0,E.pos[a],:NO])) if stype else 0,
          prior=np.array([mu[E.pos[n]] for _,n in pol]),chall_mu=mu[E.pos[a]],forced_mu=mu[E.pos[best]],picks=np.array(picks,'i2'),policy=policy,
          Y=np.stack([ys[n] for n in policy[:,2]]),rawY=np.stack([ys[n] for q,n in pol]))]
def worker(args):
    part,i,win,dd,rc,bc,num,end=args;phase=part.split('_')[-1];folder=Path(dd);ct=Counter();src=Source(i,part,folder)
    old=m.load(OLD);reader=load(rc,Reader) if rc else None;bid=load(bc,Bidder) if bc else None
    rng=np.random.default_rng(SEED+10007*i+100019*win+(1 if phase=='reader' else 20 if phase=='bidder' else 40)+int(part.startswith('smoke'))*92);rows=[]
    raw=folder/f'raw_{i}.jsonl.gz'
    with gzip.open(raw,'xt',encoding='utf8',compresslevel=1) as file:
        def note(k,z):file.write(p.enc([k,z])+'\n')
        for s,boards in src.cases(win,num,ct,end):
            note('source',s);pairs,_=p.old.inherited(s,boards,src.stuff,note,ct)
            for j0,(j,line) in enumerate(pairs):
                vv=line[1]
                if not vv['g']:continue
                key=[int(s['root']),s['k'],win,i,s['h'],j0];note('case',key)
                bun=w.open_case(j,s,vv,note,ct)
                if bun is None:continue
                P,st,E,h,lp,first=bun;spent=int(st[1]);aa=m.atoms(old,h,E,lp);m0=m.preplan(E,spent,aa);b=m0['a'];o=m0['oq']
                xx,mu=feature(E,aa,m0);ct['contexts']+=1
                if phase=='field':rec=field(E,P,st,spent,first,h,xx,mu,b,o,m0,reader,bid,rng,note,ct)
                else:rec=training(E,spent,h,xx,mu,b,o,m0,phase,reader,bid,rng,note,ct)
                for z in rec:rows.append(dict(root=key[0],k=s['k'],loc=np.array(key[2:],'i4'),**z))
                note('end',key)
    file=folder/f'data_{i}.npz';np.savez_compressed(file,**({k:np.stack([z[k] for z in rows]) for k in rows[0]} if rows else {}))
    return dict(i=i,rows=len(rows),file=file.name,data=p.dig(file),raw=p.dig(raw),counts=dict(ct))
