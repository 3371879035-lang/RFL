"""Two dossiers; on the blind path only a real, purchased question can release its receipt."""
import os,sys,gzip,time
from pathlib import Path
from functools import lru_cache
from itertools import combinations
for _k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[_k]='1'
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'shared_inquiry_v455'))
import world455 as W
from world455 import np,torch,nn,p,Counter
from train453 import stamp,data,cat
Q=list(combinations(range(4),2));N=40;SEED=4561211;BUD=(378,504,630)
W.BASES.update({k:a*10**12 for k,a in zip(('d_train','d_field','d_smoke_train','d_smoke_field'),(110,130,150,170))})
def signature(E,ia,ib,f,u):
    def laws(a):return {(t,x):y for t,x,y in E.ps[a] if x!=y}
    m,n=laws(ia),laws(ib)
    ts=sorted({t for t,x in m.keys()|n.keys() if m.get((t,x),x)!=n.get((t,x),x)})
    x,y=f['tr'],u['tr']; nf,nu=len(x),len(y)
    at=next((t for t in ts if t<max(nf,nu)),None)
    if at is None:return 0
    if nf!=nu:return 6 if nf<nu else 7
    if any(x[t+1][0][1:9]!=y[t+1][0][1:9] for t in ts if t+1<nf):return 4
    if any(j[0][1:9]!=k[0][1:9] for j,k in zip(x[at+1:],y[at+1:])):return 5
    if any(j[2]!=k[2] for j,k in zip(x[at:],y[at:])):return 3
    if f['sub'][at:]!=u['sub'][at:]:return 2
    return 1
def cuevec(old,now):
    def one(z):
        x=np.asarray([r[0][1:9] for r in z['tr']],dtype=float); acts=z['sub']
        return np.r_[len(x)/14.,np.mean([a!=r[2] for a,r in zip(acts,z['tr'])]),np.tanh(x.mean(0)/4),np.tanh((x[-1]-x[0])/4)]
    a,b=one(old),one(now);return np.r_[b,b-a].astype('f4')
class Arena:
    def __init__(self,case,E,lab,log):
        self.c=case;self.E=E;self.ids=list(map(int,[case.F,*case.ids]));self.lab=lab;self.log=log;self.cache={}
    def native(self,t,n):
        k=(t,n)
        if k not in self.cache:
            a=self.ids[n];E=self.E
            z=(E.g.ctrl(t,a) if a<16 else W.w.physical.combined(E.j.E,E.j.h,t,E.j.ep,E.j.slot,E.ps[a])[0])
            self.cache[k]=dict(bit=z['bit'],tr=z['tr'],sub=z['sub'])
            self.log('enacted',[self.c.root,self.lab,t,n,self.cache[k]])
        return self.cache[k]
    @lru_cache(maxsize=1024)
    def ref(self,t):
        z=self.E.j.ref(t);self.log('reference',[self.c.root,self.lab,t,z]);return z
    def pair(self,t,lr):
        l,r=lr;f,u=self.native(t,l),self.native(t,r);rf=self.ref(t);rows={0:f,1:u}
        d=int(p.dy(rf,rows,self.c.s['g'],0,1));cost=int(p.price(rf,rows,0,1))
        return 5*signature(self.E,self.ids[l],self.ids[r],f,u)+d+2,cost
    def dys(self,t,actions):
        f=self.native(t,0);rf=self.ref(t)
        return [int(p.dy(rf,{0:f,1:self.native(t,a)},self.c.s['g'],0,1)) for a in actions]
    def verify(self,a):
        if a==0:return np.zeros(4,'i1'),np.zeros(4,'i2')
        z=[self.pair(t,(0,a)) for t in range(150,154)]
        return np.array([v%5-2 for v,c in z],'i1'),np.array([c for v,c in z],'i2')
    def bank(self,start,n,acts):return np.array([self.dys(t,acts) for t in range(start,start+n)],'i1').T
def context(old,A,B):
    sa,fa=old.pair(101,Q[0]);sb,fb=B.pair(101,Q[0]);orig=old.native(101,0);now=A.native(109,0)
    z=dict(h=A.c.h,x=A.c.x,bh=B.c.h,bx=B.c.x[1],cue=cuevec(orig,now),obs=np.array([sa,sb],'i1'),
           prefix=np.int16(A.c.spent+B.c.spent+fa+fb+len(now['sub'])))
    return z
def labels(A,B,field):
    qs=[[A.pair(t,q) for q in Q] for t in ((111,) if field else (111,112))]
    v=[A.verify(a) for a in range(4)]; bv,bc=B.verify(2)
    return dict(z=np.array([[j[0] for j in t] for t in qs],'i1'),qfee=np.array([[j[1] for j in t] for t in qs],'i2'),
          vd=np.stack([x[0] for x in v]),vfee=np.stack([x[1] for x in v]),bv=bv,bc=bc,
          hb=A.bank(220 if field else 360,16,range(4)),yb=A.bank(320 if field else 400,32 if field else 16,range(4)),
          by=B.bank(320 if field else 400,32 if field else 16,[2])[0])
def work(args):
    part,i,win,dd,num,until,ck=args;out=Path(dd);field=part.endswith('field');torch.set_num_threads(1)
    src=W.Source(i,win,part,out);seen=set();cs=[];rows=[];ct=Counter();rng=np.random.default_rng(SEED+117*i+31907*win)
    if field:
        from study456 import blind,loadnets
        nets=loadnets(ck)
    raw=out/f'raw_{i}.jsonl.gz'
    with gzip.open(raw,'xt',encoding='utf8',compresslevel=1) as f:
        def log(k,z):f.write(p.enc([k,z])+'\n')
        for s,boards in src.cases(win,num,ct,until):
            if s['root'] in seen:continue
            log('source',s);pairs,_=p.old.inherited(s,boards,src.stuff,log,ct)
            for ix,(j,line) in enumerate(pairs):
                vv=line[1]
                if not vv['g']:continue
                bun=W.w.open_case(j,s,vv,log,ct)
                if bun is None:continue
                c=W.Case(bun,s,ix,log);old=Arena(c,c.E,0,log);alt=None
                if not cs:
                    other=next(b for b in boards if b is not j)
                    assert any(j is b for b in boards)
                    _,rr=c.E.g.trial(100,[c.first]);g=p.Plant(other,s,vv['F'])
                    E=W.w.Expanded(g,s,rr[c.F])
                    assert c.E.ps==E.ps and c.F==E.F
                    alt=Arena(c,E,1,log)
                seen.add(c.root);cs.append((old,alt));break
            if len(cs)!=2:continue
            (old,alt),(B,_)=cs;log('stream',[old.c.root,B.c.root])
            for switch in ([0,1] if field else [int(rng.integers(2))]):
                A=(old,alt)[switch];pub=context(old,A,B);log('public',[switch,pub['obs'],int(pub['prefix']),pub['cue']])
                if field:
                    # This function finishes all real decisions before unbought probes or either evaluation bank is opened.
                    record=blind(nets,pub,A,B,log)
                else:record={}
                record.update(pub);record.update(labels(A,B,field))
                record.update(roots=np.array([A.c.root,B.c.root],'i8'),switch=np.int8(switch),kind=np.array([A.c.s['k'],B.c.s['k']]))
                rows.append(record)
            cs=[];Arena.ref.cache_clear()
    ct['complete_streams']=len(rows)//(2 if field else 1);ct['tail']=len(cs)
    dest=out/f'data_{i}.npz';np.savez_compressed(dest,**({k:np.stack([x[k] for x in rows]) for k in rows[0]} if rows else {}))
    return dict(i=i,rows=len(rows),counts=dict(ct),file=dest.name,data=p.dig(dest),raw=p.dig(raw))
