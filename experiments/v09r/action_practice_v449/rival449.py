from replica_source449 import cases_new
from practice449 import *
RIV=('diagnostic','direct_rival','ordinary_equal','no_question');DST=ROOT/'rival_field'
def worker(i):
    out=DST;ct=Counter();rows=[];tools=old.tools447();agent=Agent('learned')
    with gzip.open(out/('raw_%d.jsonl.gz'%i),'xt',encoding='utf8',compresslevel=1) as f:
        def note(k,v):f.write(enc([k,v])+'\n')
        for s,boards in cases_new(i,out,ct):
            note('s449',s);pairs,common=old.inherited(s,boards,tools,note,ct)
            for b,(j,lan) in enumerate(pairs):
                v=lan[1]
                if not v['g']:continue
                ct['same_entry']+=1;g=Plant(j,s,v['F']);F=g.F;legal=g.legal;H=agent.begin(v['X'],feat(g.rules,F,g.old,legal,g.g),F,legal);w0=H.w
                q,nom0,oldv,newv=H.scout(w0,0,legal,'full');note('proposal449',[b,F,q,nom0])
                if q is None:continue
                ct['wants_to_buy']+=1;ce=claim(H,w0,q,0,legal);p0,p1=ce['recommend']
                if not ce['different'] or F not in (p0,p1):continue
                rival=p0 if p1==F else p1;qo=nom0 if nom0!=F else ranked(w0,H,legal)
                qs=[int(q),int(rival),int(qo),-1];D=Desk(g,note,ct);acts=[];fin=[];cost=[];ds=[];ns=[];moves=[];sign=[];csu=[];csw=[]
                for nm,a in zip(RIV,qs):
                    cert=None if a<0 else ce if a==q else claim(H,w0,a,0,legal);sign.append(cert);note('pre449',[nm,a,cert])
                for k,(a,cert) in enumerate(zip(qs,sign)):
                    if a<0:wp=w0.copy();c=0;n=nom0;du=9;m=0
                    else:
                        du,vec,c=D.buy(100,a);sym=H.symbol(vec,du);wp=H.update(w0,a,sym,'full');n=int(H.utility(wp,c,legal)[1][0]);assert cert['nom_by_real_price'][sym][c]==n;m=int(n!=cert['unread_by_real_price'][c]);note('paid449',[k,a,du,sym,c])
                    acts.append(n);ds.append(du);moves.append(m);csu.append(c);csw.append(wp);note('nomR449',[k,n])
                for k,n in enumerate(acts):
                    w1=csw[k];c=int(csu[k]);sums=[]
                    if n!=F:
                        for t in range(4):
                            more=H.gate(w1,n,c,sum(sums),4-t);note('gateR449',[k,n,130+t,more,int(t==0 or more>0)])
                            if t and not more:break
                            du,vec,fee=D.buy(130+t,n);sums.append(du);c+=fee;w1=H.update(w1,n,H.symbol(vec,du),'full');note('readR449',[k,130+t,n,du,fee])
                    a=n if sum(sums)>0 else F;fin.append(a);cost.append(c);ns.append(len(sums));note('sealR449',[k,n,a,sums,c])
                future=[];cand=[];tested=[];paidset=sorted(set([F,*acts,*fin,*qs[:3]]))
                for t in range(270,302):
                    ref,rr=g.trial(t,paidset);note('futureR449',[t,compact_receipt(ref,rr)]);val={a:dy(ref,rr,g.g,F,a) for a in paidset};future.append([val[a] for a in fin]);cand.append([val[a] for a in acts]);tested.append([val[a] for a in qs[:3]]);ct['future_runs']+=len(rr)
                rows.append(dict(rt=s['root'],b=b,F=F,old=g.old,q=qs,nom=acts,fin=fin,delta=ds,changed=moves,cs=csu,nconfirm=ns,cost=cost,Y=future,candidate=cand,tested=tested))
            note('endR449',s['root'])
    return shard(out,i,rows,ct)
if __name__=='__main__':
    DST.mkdir();(DST/'world').mkdir();wr(DST/'start.json',dict(utc=time.time(),start=6560449000000,windows=3,files={k:dig(ROOT/k) for k in ('RIVAL_TEST.md','replica_source449.py','rival449.py','net449.py','practice449.py','learned/lock.json')}))
    with ProcessPoolExecutor(8) as p:r=list(p.map(worker,range(8)))
    done('rival_field',r)
