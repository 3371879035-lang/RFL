"""A paid public observation is an action. Its worth is learned from the action it changed."""
import numpy as np
from scipy.linalg import solve
from dataclasses import dataclass

SLOTS=np.arange(3,8)
def choose(m,tie):
    return (m>0)|((m==0)&tie)
def features(f,margin,goal):
    return np.column_stack((f,margin,np.where(goal==1,1.,-1.))).astype(float)
def solve_ridge(gram,rhs,lam,anchor):
    return solve(gram+lam*np.eye(len(rhs)),rhs+lam*anchor,assume_a='pos',check_finite=False)
@dataclass
class Bundle:
    public:np.ndarray
    each:np.ndarray
    freq:np.ndarray
    gate:np.ndarray
    def dump(self):return dict(public=self.public,each=self.each,freq=self.freq,gate=self.gate)
    @classmethod
    def empty(cls,d):return cls(np.zeros(d),np.zeros((5,d)),np.full(5,.2),np.zeros(6))
    def predict(self,x,margin,tie,goal):
        values=np.clip(margin[:,None]+x@self.each.T,-1,1)
        avg=values@self.freq
        a0=choose(avg,tie);a=choose(values,tie[:,None])
        diff=a.astype(int)-a0[:,None].astype(int)
        b=(abs(diff))@self.freq;v=(diff*values)@self.freq
        eta=np.divide(v,b,out=np.zeros_like(v),where=b>0)
        spread=np.sqrt(((values-avg[:,None])**2)@self.freq)
        g=np.stack((np.ones(len(b)),eta,abs(avg),spread,b,np.where(goal==1,1.,-1.)),1)
        learned=b*np.clip(eta+g@self.gate,-1,1)
        return dict(a=a,a0=a0,public=choose(margin+x@self.public,tie),m=values,avg=avg,eta=eta,b=b,v=v,G=learned,g=g)

class Memory:
    """Sufficient statistics of one count per actual practice; raw tickets independently archived."""
    def __init__(self,d):
        self.gram=np.zeros((5,d,d));self.rhs=np.zeros((5,d));self.n=np.zeros(5,int)
        self.gg=np.zeros((6,6));self.gy=np.zeros(6);self.switches=0
    def observe(self,x,margin,s,y,forecast):
        j=s-3;assert np.isin(s,SLOTS).all()
        actual=forecast['a'][np.arange(len(s)),j]
        switch=actual!=forecast['a0']
        d=(actual.astype(int)-forecast['a0'].astype(int))*y
        for v in range(5):
            I=j==v;X=x[I];self.gram[v]+=X.T@X;self.rhs[v]+=X.T@(y[I]-margin[I]);self.n[v]+=I.sum()
        G=forecast['g'][switch];self.gg+=G.T@G;self.gy+=G.T@(d[switch]-forecast['eta'][switch]);self.switches+=int(switch.sum())
        return switch,d
    def proposal(self,reg):
        w=solve_ridge(self.gram.sum(0),self.rhs.sum(0),reg[0],np.zeros(self.rhs.shape[1]))
        v=np.stack([solve_ridge(a,y,reg[1],w) for a,y in zip(self.gram,self.rhs)])
        return Bundle(w,v,(self.n+1)/(5+self.n.sum()),solve_ridge(self.gg,self.gy,reg[2],np.zeros(6)))

def allocate(benefit,lottery,price,size):
    selected=np.zeros(len(lottery),bool);random=np.zeros(len(lottery),bool)
    for start in range(0,len(lottery),size):
        end=min(start+size,len(lottery));v=benefit[start:end];coin=lottery[start:end]
        order=np.lexsort((coin,-v));take=order[v[order]>price][:(end-start)//2]
        selected[start+take]=True
        random[start+np.argsort(coin,kind='stable')[:len(take)]]=True
    return selected,random

def act_for(belief,asked,actual):
    a=belief['a0'].copy();i=np.flatnonzero(asked)
    assert np.isin(actual[i],SLOTS).all()
    a[i]=belief['a'][i,actual[i]-3]
    return a
