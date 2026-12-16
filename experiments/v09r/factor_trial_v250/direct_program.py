"""A hypothesis is nominated before its confirmation sample exists."""
from itertools import combinations
import numpy as np
from program import choose_max, contrasts, MASKS

PAIRS = list(combinations(range(4),2))


class DirectTrial:
    def __init__(self, mem, focal, order1, order2, tie1, tie2):
        self.f=focal
        self.order2=order2
        self.tie2=tie2
        w,p,m=mem.prediction()
        squares=[[focal,focal^(1<<i),focal^(1<<j),focal^((1<<i)|(1<<j))] for i,j in PAIRS]
        values=[p[b].max(axis=0)@w-max(m[b]) for b in squares]
        k=choose_max(values,list(range(6)),tie1)
        self.square=squares[k]
        self.pair=PAIRS[k]
        self.discovery=[self.square[k] for k in order1]
        self.mask=None
        self.test=[]
        self.seen=[]
        self.accept=None

    def nominate(self, mem):
        d=contrasts(mem.prediction()[2],self.f)
        options=[MASKS.index(a^self.f) for a in self.square[1:]]
        ix=choose_max(d,options,self.tie2)
        self.mask=MASKS[ix]
        self.estimate=float(d[ix])
        self.candidate=self.f^self.mask
        block=(self.square if self.mask.bit_count()==2 else [self.f,self.f,self.candidate,self.candidate])
        self.test=[block[k] for k in self.order2]

    def confirm_observation(self, plan,y):
        assert plan==self.test[len(self.seen)]
        self.seen.append((int(plan),int(y)))
        if len(self.seen)==4:
            means={a:np.mean([v for b,v in self.seen if b==a]) for a in set(self.test)}
            self.empirical=float(means[self.candidate] - max(v for a,v in means.items() if a!=self.candidate))
            self.accept=self.empirical>0

    def practiced_choice(self, menu):
        if self.accept is not None and set(menu)=={self.f,self.candidate}:
            return self.candidate if self.accept else self.f
        return None

    def report(self):
        return dict(f=self.f,pair=self.pair,discovery=self.discovery,mask=self.mask,candidate=self.candidate,
                    estimate=self.estimate,confirm=self.seen,d_test=self.empirical,accept=self.accept)
