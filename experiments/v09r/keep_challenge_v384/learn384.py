"""Two rival explanations and a paid action to disambiguate them. No environment or terminal in decide()."""
from pathlib import Path
import sys
import numpy as np
from scipy.special import expit
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'rival_scope_v379'))
from learner379 import Tree
CATS=np.array([-1.,0.,1.]); P=18
def names(t):return [f'{t}_field{j}' for j in range(1,8)]+[t+'_flag0',t+'_flag1']+[f'{t}_default{a}' for a in range(4)]
NAMES=['goal_timely']+names('t2')+[f't2_submit{a}' for a in range(4)]+names('t3')+[f't2_executed{a}' for a in range(4)]
def public(v):return np.c_[v[:,1:8]/6,(v[:,8]&1)!=0,(v[:,8]&2)!=0,np.eye(4)[v[:,9]]]
def features(g,b2,req2,b3,executed):
    return np.c_[g==1,public(b2),np.eye(4)[req2],public(b3),np.eye(4)[executed]]
def prob(cnt):return cnt/cnt.sum(-1,keepdims=True)
def bins(tr,x):return tr.predict(x,1)[1]
def learn_tree(x,y):
    if not len(y):return Tree([dict(mean=[0.])])
    return Tree.fit(x,y[:,None].astype(float),np.ones(len(y)),np.zeros((len(y),1)))
def winner(d,nom):
    v=d.copy();v[np.arange(len(v)),nom]=-np.inf
    return np.argmax(np.c_[np.zeros(len(d)),v],1)-1
class Cases:
    def __init__(self,data=None):self.rows=[] if data is None else [data]
    def add(self,x,a,y,fold):self.rows.append((x.copy(),a.copy(),y.copy(),fold.copy()))
    def arrays(self):return tuple(np.concatenate(v) for v in zip(*self.rows))
class Model:
    def __init__(self,trees=None):self.f=[] if trees is None else trees
    def fit(self,h,split):
        X,A,Y,F=h.arrays()
        if split:self.f=[]
        for a in range(4):
            use=A==a;G=use&(F<2);E=use&(F>=2)&(F<4);W=use&(F==4)
            if split:
                self.f.append(dict(trees=[learn_tree(X[G,:P],Y[G]),learn_tree(X[G],Y[G])]))
            m=self.f[a];m['counts']=[]
            for tr,xx in zip(m['trees'],[X[:,:P],X]):
                c=np.full((len(tr.nodes),3),.5);np.add.at(c,(bins(tr,xx[E]),Y[E]+1),1)
                m['counts'].append(c)
            i,j=[bins(tr,v) for tr,v in zip(m['trees'],(X[W,:P],X[W]))];y=Y[W]+1
            p,q=[prob(c) for c in m['counts']]
            m['logodds']=np.bincount(j,weights=np.log(q[j,y]/p[i,y]),minlength=len(q))
        return self
    def pack(self):
        return [dict(trees=[z.nodes for z in u['trees']],counts=[v.tolist() for v in u['counts']],logodds=u['logodds'].tolist()) for u in self.f]
    @classmethod
    def restore(cls,data):
        return cls([dict(trees=[Tree(v) for v in z['trees']],counts=[np.array(v) for v in z['counts']],logodds=np.array(z['logodds'])) for z in data])
    def predict(self,x,nom):
        n=len(x);ps=np.empty((n,4,3));qs=ps.copy();wt=np.empty((n,4));np0=wt.copy();nq0=wt.copy();leaf=np.empty((n,4,2),int)
        for a,m in enumerate(self.f):
            i,j=[bins(t,v) for t,v in zip(m['trees'],(x[:,:P],x))];leaf[:,a,0]=i;leaf[:,a,1]=j
            cp,cq=m['counts'][0][i],m['counts'][1][j];ps[:,a]=prob(cp);qs[:,a]=prob(cq)
            np0[:,a]=cp.sum(1);nq0[:,a]=cq.sum(1);wt[:,a]=expit(m['logodds'][j])
        mix=(1-wt[:,:,None])*ps+wt[:,:,None]*qs
        d=mix@CATS;pre=ps@CATS;post=qs@CATS
        choose=winner(d,nom);jv=np.zeros_like(d);ii=np.arange(n)
        v=d.copy();v[ii,nom]=-np.inf
        for a in range(4):
            best=np.maximum(0,v[:,np.arange(4)!=a].max(1));p=mix[:,a];w=wt[:,a,None]*qs[:,a]/p
            dp=(np0[:,a,None]*pre[:,a,None]+CATS)/(np0[:,a,None]+1)
            dq=(nq0[:,a,None]*post[:,a,None]+CATS)/(nq0[:,a,None]+1)
            after=(1-w)*dp+w*dq
            jv[:,a]=(p*np.maximum(best[:,None],after)).sum(1)-np.maximum(best,d[:,a])
        jv=np.maximum(jv,0);jv[ii,nom]=-1
        return dict(mix=mix,pre=ps,post=qs,weight=wt,leaf=leaf,j=jv,choose=choose,pre_choice=winner(pre,nom),post_choice=winner(post,nom))
def propose(pred,ties):
    J=pred['j'];best=J.max(1);a=np.where(np.abs(J-best[:,None])<1e-12,ties,-1).argmax(1)
    return a,best
def allocate(priority,lot,q,directed):
    order=np.argsort(lot,kind='stable')
    if not directed:return order[:q]
    n0=(q+1)//2;remain=order[n0:];best=remain[np.argsort(-priority[remain].round(12),kind='stable')]
    return np.r_[order[:n0],best[:q-n0]]
