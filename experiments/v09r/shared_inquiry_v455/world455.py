"""Fresh native task streams. On the blind side receipts are requested only after the action is fixed."""
from model455 import *
import gzip
from functools import lru_cache
BASES=dict(train=31000000000000,field=51000000000000,smoke_train=71000000000000,smoke_field=81000000000000)
class Source(p.Source):
    def __init__(self,i,win,part,out):
        self.i=i;self.seed=SEED;self.tag='blind' if part.endswith('field') else 'trial'
        E=p.E;c=p.rd(E.old.ev.S4/'run1'/'start.json')['cfg'];c['seed']=SEED;c['starts'][self.tag]=BASES[part]+win*5000000000+i*100000000
        self.cfg=c;self.S,self.lib,self.ip,self.early,self.late=E.old.ev.sameC((c,out/'world'),i,None)
        self.ag={k:E.old.ev.Learner(E.old.ev.V5/'feedback_v405',i,k) for k in 'UT'};self.pr={k:E.old.ev.oldmodel(i,k) for k in 'UT'};self.stuff=p.old.tools447()
@lru_cache(None)
def parents():
    ck=PREV/'run_45m_20261210'/'ck'
    return m.load(prev.OLD),prev.load(ck/'reader_final.pt',prev.Reader),prev.load(ck/'bidder_final.pt',prev.Bidder)
class Case:
    def __init__(self,bun,s,j0,log):
        P,st,E,h,lp,first=bun;self.P=P;self.st=st;self.E=E;self.s=s;self.first=first;self.spent=int(st[1]);self.F=int(E.F);self.root=int(s['root']);self.j=j0
        main,r,bi=parents();aa=m.atoms(main,h,E,lp);m0=m.preplan(E,self.spent,aa);x,mu=prev.feature(E,aa,m0);b=m0['a'];o=m0['oq']
        tab,v=prev.tables(r,E,x,h,b,o,self.spent);val,fr=prev.bids(bi,E,x,h,b,o,v);self.legacy=prev.decision(E,val,1);self.ltab=tab
        ids=E.ids;used=[int(o)];d=next(int(ids[i]) for i in np.argsort(-val[:,0],kind='stable') if ids[i]!=E.F and ids[i] not in used);used.append(d)
        order=sorted(range(len(ids)),key=lambda i:(ids[i]<16,-fr[i],i));used.append(next(int(ids[i]) for i in order if ids[i]!=E.F and ids[i] not in used))
        self.ids=used;self.h=h.astype('f4');self.x=x[[E.pos[a] for a in used]].astype('f4');self.log=log;self.cache={}
        log('dossier',dict(root=self.root,kind=s['k'],branch=j0,F=self.F,first=first,spent=self.spent,ids=used,rules=[E.ps[n] for n in used]))
    def one(self,t,a):
        k=(int(t),int(a))
        if k not in self.cache:
            rf,rr=self.E.trial(t,[a]);self.log('physical',[self.root,t,int(a),w.compact_receipt(rf,rr)])
            dy=int(p.dy(rf,rr,self.s['g'],self.F,a));fee=int(p.price(rf,rr,self.F,a));sym=5*prev.local(self.E,a,rr[self.F],rr[a])+dy+2
            self.cache[k]=(int(sym),fee)
        return self.cache[k]
    def observe(self,typ,visit,a):
        if typ=='probe':return self.one(101+10*visit,a)
        if typ=='next':return self.one(102+10*visit,a)
        vs=[self.one(130+20*visit+j,a) for j in range(4)];return tuple(map(np.asarray,zip(*vs)))
    def future(self,visit,a,field):
        t=(270+50*visit) if field else (400+20*visit)
        return np.array([self.one(k,a)[0]%5-2 for k in range(t,t+(32 if field else 16))],'i1')
    def legacy_once(self,typ,balance):
        P,st=self.P,self.st;F=self.F;n=F;q=-1;spent=0;ds=[];partial=False
        if typ=='v454_once':
            cat,a=self.legacy;q=a if cat else -1
            if q>=0:
                if balance<42:return F,0,[-1,F,False,[]]
                sym,fee=self.observe('probe',0,a);spent+=fee;n=int(self.ltab[0,self.E.pos[a],sym])
            else:n=a
            if n!=F and balance-spent>=168:
                sy,fc=self.observe('verify',0,n);ds=list(map(int,sy%5-2));spent+=int(fc.sum())
            elif n!=F:partial=True
            return (n if sum(ds)>0 else F),spent,[q,n,partial,ds]
        q=P.question(st,'full')[0]
        if q>=0:
            if balance<42:return F,0,[-1,F,False,[]]
            _,fc=self.observe('probe',0,q);st=P.ask(st,q);spent+=fc
        n=int(P.view(st)['nom']);weights,own,_=st
        if n!=F:
            for j in range(4):
                if j and not P.h.gate(weights,n,own,sum(ds),4-j):break
                if balance-spent<42:partial=True;break
                dy,proc,fc=P.d.buy(130+j,n);obs,fee=self.one(130+j,n);assert fc==fee and dy==obs%5-2
                spent+=fc;own+=fc;ds.append(dy);weights=P.h.update(weights,n,P.h.symbol(proc,dy),'full')
        dep=n if sum(ds)>0 and not partial else F
        return dep,spent,[q,n,partial,ds]
class Live:
    def __init__(self,cs):self.cs=cs
    def get(self,typ,c,visit,a):
        out=[self.cs[i].observe(typ,visit,self.cs[i].ids[k]) for i,k in zip(c,a)];return tuple(map(np.asarray,zip(*out)))
def public(cs,order):
    return dict(h=np.stack([c.h for c in cs]),x=np.stack([c.x for c in cs]),spent=np.array([c.spent for c in cs],'i2'),
                roots=np.array([c.root for c in cs],'i8'),kind=np.array([c.s['k'] for c in cs]),F=np.array([c.F for c in cs],'i2'),ids=np.array([c.ids for c in cs],'i2'),order=order)
def train_packet(cs,order):
    z=public(cs,order)
    for name,kind in [('s','probe'),('n','next'),('v','verify')]:
        r=[[[c.observe(kind,v,a) for a in c.ids] for v in range(2)] for c in cs]
        z[{'s':'ss','n':'sn','v':'vs'}[name]]=np.asarray([[[it[0] for it in row] for row in rep] for rep in r],'i1')
        if kind!='next':z['sc' if kind=='probe' else 'vc']=np.asarray([[[it[1] for it in row] for row in rep] for rep in r],'i2')
    z['yy']=np.asarray([[[c.future(v,a,False) for a in c.ids] for v in range(2)] for c in cs],'i1')
    return z
def worker(args):
    part,i,win,dd,cp,num,until=args;field=part.endswith('field');out=Path(dd);ct=Counter();src=Source(i,win,part,out);rs=[];cs=[];seen=set()
    net=tuple(load(q) for q in cp) if field else None;rng=np.random.default_rng(SEED+i*1021+win*17101+int(field)*71017)
    raw=out/f'raw_{i}.jsonl.gz'
    with gzip.open(raw,'xt',encoding='utf8',compresslevel=1) as f:
        def log(k,z):f.write(p.enc([k,z])+'\n')
        for s,boards in src.cases(win,num,ct,until):
            if s['root'] in seen:continue
            log('source',s);pairs,_=p.old.inherited(s,boards,src.stuff,log,ct)
            for j0,(j,line) in enumerate(pairs):
                vv=line[1]
                if not vv['g']:continue
                bun=w.open_case(j,s,vv,log,ct)
                if bun is None:continue
                case=Case(bun,s,j0,log);seen.add(case.root);cs.append(case);break
            if len(cs)==D:
                order=np.r_[np.arange(D),rng.permutation(D)].astype('i2');log('stream',[len(rs),[c.root for c in cs],order])
                if field:
                    from field455 import play
                    record=play(net,cs,order,log)
                else:record=train_packet(cs,order)
                rs.append(record);log('end_stream',len(rs)-1);cs=[]
    ct['streams']=len(rs);ct['unpaired_tail']=len(cs);file=out/f'data_{i}.npz'
    np.savez_compressed(file,**({k:np.stack([v[k] for v in rs]) for k in rs[0]} if rs else {}))
    return dict(i=i,rows=len(rs),counts=dict(ct),file=file.name,data=p.dig(file),raw=p.dig(raw))
