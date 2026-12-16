"""Compile the accepted expression into a frozen threshold action network."""
import hashlib,json
from types import SimpleNamespace
from learner import value

class ScopeNet:
    def __init__(self,prop):
        self.prop=prop
        ins=[];idx={};sources=[]
        def build(c):
            c=freeze(c)
            if c in idx:return idx[c]
            if c[0]==0:
                node=(len(sources),)
                sources.append(c[1:])
            else:
                _,tab,u,v=c
                i,j=build(u),build(v)
                weights=[]
                for q in range(4):
                    if tab>>q&1:
                        a,b=q&1,q>>1
                        weights.append((2*a-1,2*b-1,a+b))
                node=(i,j,tuple(weights))
            idx[c]=len(ins);ins.append(node)
            return idx[c]
        self.output=() if prop is None else tuple((build(c),f) for c,f in prop["aliases"])
        self.inputs=tuple(sources);self.instructions=tuple(ins)
    def fire(self,bits):
        if not self.output:return False
        activ=[]
        for s in self.instructions:
            if len(s)==1:activ.append(int(bits[s[0]]))
            else:
                i,j,n=s;u,v=activ[i],activ[j]
                activ.append(int(any(a*u+b*v>=t for a,b,t in n)))
        return all((activ[i]^f)==self.prop["branch"] for i,f in self.output)
    def at(self,x):
        b=tuple(int(2*value(x,i,j)<=t) for i,j,t in self.inputs)
        return self.fire(b)

def freeze(v):
    return tuple(freeze(i) for i in v) if isinstance(v,(tuple,list)) else v

class WholeActor:
    def __init__(self,base,old_scope,macro,declared):
        self.old=tuple(old_scope);self.macro=tuple(macro);self.net=ScopeNet(declared)
        self.base=SimpleNamespace(rep=(*base.rep,*self.net.inputs),predictor=base.predictor)
        self.entries=(self.old,) if declared else ()
        payload=[base.identity,self.old,self.macro,None if declared is None else
                 [declared["branch"],declared["aliases"]]]
        self.signature=(base.identity if not declared else
                        hashlib.sha256(json.dumps(payload,separators=(",",":")).encode("ascii")).hexdigest())
    def get(self,k):
        n=len(self.old)
        return self.macro if tuple(k[:n])==self.old and self.net.fire(k[n:]) else ()
