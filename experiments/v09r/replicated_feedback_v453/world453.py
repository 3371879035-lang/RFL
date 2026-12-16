from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
PV=HERE.parent/'prospective_feedback_v452'
sys.path.insert(0,str(PV))
import practice452 as v
from practice452 import p,K,np,torch,nn,fn,tf,BUD
from arena449 import compact_receipt,unpack
import common414 as physical
from collections import Counter
SEED=4531210
ROOTS={'train':15500453000000,'field':16100453000000,'smoke_train':16700453000000,'smoke_field':17200453000000}
class Source(p.Source):
    def __init__(self,i,part,out):
        self.i=i;self.seed=SEED;self.tag='blind' if part.endswith('field') else 'trial'
        E=p.E;c=p.rd(E.old.ev.S4/'run1'/'start.json')['cfg'];c['seed']=SEED;c['starts'][self.tag]=ROOTS[part];self.cfg=c
        self.S,self.lib,self.ip,self.early,self.late=E.old.ev.sameC((c,out/'world'),i,None)
        self.ag={k:E.old.ev.Learner(E.old.ev.V5/'feedback_v405',i,k) for k in 'UT'}
        self.pr={k:E.old.ev.oldmodel(i,k) for k in 'UT'};self.stuff=p.old.tools447()
def visible(a,b):
    x,y=a['tr'],b['tr']
    if len(x)!=len(y) or any(u[0][1:9]!=v0[0][1:9] for u,v0 in zip(x,y)):return 3
    if any(u[2]!=v0[2] for u,v0 in zip(x,y)):return 2
    return int(a['sub']!=b['sub'])
def point(t,src,dst,base,hist):
    if t is None:return np.zeros(32,'f4')
    tr=hist['tr'];reached=int(t<len(tr));x=np.asarray(tr[t][0][1:9],float) if reached else np.zeros(8)
    d=x-np.asarray(tr[t-1][0][1:9],float) if t and reached else np.zeros(8)
    eye=np.eye(4)
    return np.r_[1,t/14.,dst!=base,eye[src],eye[dst],eye[base],reached,np.tanh(x/4),np.tanh(d/3)].astype('f4')
class Expanded:
    def __init__(self,g,s,hist):
        self.g=g;self.F=g.F;self.src=s;self.j=g.j;self.memo={}
        self.ids=list(map(int,np.flatnonzero(g.legal)));self.ps={};self.locals={}
        f0,f1=divmod(g.F,4);old=[(int(t),int(a),int(b)) for t,a,b in s['r']]
        self.carry=[(t,a,b) for (t,a,_),b in zip(old,[f0,f1])]
        for n in self.ids:
            self.ps[n]=[(t,a,int(b)) for (t,a,_),b in zip(old,divmod(n,4))]
        occupied={t for t,a,b in old};triples=set()
        for tr in (s['original'],hist):
            for t,a in enumerate(tr['sub']):
                if t<4 or t in occupied:continue
                for b in range(4):
                    if b!=a and (t!=4 or s['early_legal'][b]):triples.add((t,int(a),b))
        for n,k in enumerate(sorted(triples),16):self.ps[n]=self.carry+[k];self.ids.append(n)
        self.ids=np.asarray(self.ids,'i2');self.pos={int(n):i for i,n in enumerate(self.ids)}
        X=[]
        for n in self.ids:
            rules=self.ps[n]
            emb=[point(t,a,b,z,hist) for (t,a,b),z in zip(rules[:2],(f0,f1))]
            emb.append(point(*rules[2],rules[2][1],hist) if len(rules)>2 else point(None,0,0,0,hist))
            X.append(np.r_[*emb,n>=16,n==g.F])
        self.features=np.array(X,'f4')
    def trial(self,t,ids):
        ids=sorted({self.F,*map(int,ids)});ref,ans=self.g.trial(t,[a for a in ids if a<16])
        for a in ids:
            if a<16:continue
            if (t,a) not in self.memo:
                z,h=physical.combined(self.j.E,self.j.h,t,self.j.ep,self.j.slot,self.ps[a])
                self.memo[t,a]=dict(bit=z['bit'],tr=z['tr'],sub=z['sub'])
            ans[a]=self.memo[t,a]
        return ref,ans
def measured(E,t,acts,note,label,ct):
    r,rr=E.trial(t,acts);note(label,[t,compact_receipt(r,rr)])
    ct[label+'_program_runs']+=len(rr);ct[label+'_billed_physical_steps']+=r['steps']+sum(len(x['sub']) for x in rr.values())
    out={}
    for a in rr:
        y=int(p.dy(r,rr,E.g.g,E.F,a));s=5*visible(rr[E.F],rr[a])+y+2
        out[a]=(s,y,int(p.price(r,rr,E.F,a)))
    return out
def open_case(j,s,vv,note,ct):
    ag,base,oldnet,px=v.pairs_and_models();g=p.Plant(j,s,vv['F']);X=np.asarray(vv['X'],'f4')
    A=p.feat(g.rules,g.F,g.old,g.legal,g.g);H=ag.begin(X,A,g.F,g.legal);xn=(X-ag.bank['mx'])/ag.bank['sx']
    D=p.Desk(g,H,xn,A,note,ct);P=K.Policy(D,base,oldnet,px,note);first=P.question(P.init,'old_self')[0]
    if first<0:return None
    st=P.ask(P.init,first);_,oldrec=g.trial(100,[first]);exp=Expanded(g,s,oldrec[g.F])
    w,b,seq=st;h=np.r_[np.arcsinh(xn),w,np.eye(30)[seq[0][1]],b/42,int(s['g'])&1,int(bool(int(s['g'])&2))].astype('f4')
    prior=(w@H.yv.reshape(len(w),-1)).reshape(16,5);avg=prior[g.legal & (np.arange(16)!=g.F)].mean(0)
    lp=np.log(np.stack([prior[a] if a<16 else avg for a in exp.ids]).clip(1e-7)).astype('f4')
    assert len(h)==252 and exp.features.shape==(len(lp),98)
    return P,st,exp,h,lp,first
