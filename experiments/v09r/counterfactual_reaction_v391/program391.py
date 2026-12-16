"""Learn two-step response programs from executed pairs. No simulator imports, root IDs, or terminal features in act()."""
import numpy as np
MODES=('open','receipt','live','scalar')
FIELDS=('heat','intake','slack','remaining','ready_count','ready_work','next_release','on_time','intact','default0','default1','default2','default3')
def eye(a,n=4):return (np.asarray(a)[...,None]==np.arange(n)).astype(float)
def enc(o):
    o=np.asarray(o);return np.concatenate((o[...,1:8],(o[...,8:9]&1),((o[...,8:9]>>1)&1),eye(o[...,9])),-1)
PRE_NAMES=tuple([f'{t}_{n}' for t in ('t2','t3') for n in FIELDS]+[f'd23_{n}' for n in FIELDS[:9]]+[f'{w}{i}' for w in ('submitted2_','executed2_','reference3_','alternate3_','my_request3_') for i in range(4)]+['goal_on_time','from_case','slot','reference_keep','alternate_keep','my_keep']+[f'{w}_{n}' for w in ('reference','alternative') for n in ('gain_only','loss','both')])
RECEIPT_NAMES=('public_nom4_0','public_nom4_1','public_nom4_2','public_nom4_3','executed3_0','executed3_1','executed3_2','executed3_3','received_not_submitted')
LIVE_NAMES=tuple(RECEIPT_NAMES)+tuple([f't4_{n}' for n in FIELDS[:9]]+[f'd34_{n}' for n in FIELDS[:9]])
def prefeatures(O,Q,A,g,B,C,fromcase,belief):
    O=np.asarray(O);Q=np.asarray(Q);A=np.asarray(A);o2,o3=enc(O[:,2]),enc(O[:,3]);n=len(g);lst=[]
    for u,a in enumerate((B,C)):
        req=np.where(a<0,O[:,3,9],a);lst.append(np.c_[o2,o3,o3[:,:9]-o2[:,:9],eye(Q[:,2]),eye(A[:,2]),eye(B),eye(C),eye(req),g==1,fromcase,np.full(n,u),B<0,C<0,a<0,belief.reshape(n,6)])
    return np.stack(lst,1).astype(np.float32)
def livefeatures(old,new,sub,exe):
    o3=enc(old);o4=enc(new);return np.r_[eye(new[9]),eye(exe),sub!=exe,o4[:9],o4[:9]-o3[:9]].astype(np.float32)
def categories(bits,goal):
    b=bits[:,0,0][:,None,None];gain=(((bits&~b)&goal[:,None,None])!=0);loss=(b&~bits)!=0
    return gain.astype(np.int16)+2*loss
def util(c):return (c==1).astype(int)-(c>=2).astype(int)
def rfeatures(pre,live,mode):
    if mode=='open':return pre
    return np.concatenate((pre,live[...,:len(RECEIPT_NAMES)] if mode=='receipt' else live),-1)
def names(mode):return PRE_NAMES+(() if mode=='open' else RECEIPT_NAMES if mode=='receipt' else LIVE_NAMES)
class Tree:
    def __init__(self,nodes):self.nodes=nodes
    @classmethod
    def zero(cls,origin):return cls([dict(value=np.asarray(origin).ravel().tolist(),n=0)])
    @classmethod
    def fit(cls,X,Y,S,origin,cfg):
        n=len(X)
        if not n:return cls.zero(origin)
        X=np.asarray(X,np.float32);Y=np.asarray(Y,float);S=np.asarray(S,float);mass=cfg['parent_mass'];nodes=[]
        leaf=max(cfg['leaf_floor'],int(np.ceil(n**(1/3))));depth=max(1,int(np.floor(np.log2(max(2,np.sqrt(n)/2)))))
        def branch(ix,prior,h):
            m=len(ix);v=(Y[ix].sum(0)+mass*prior)/(m+mass);j=len(nodes);node=dict(value=v.tolist(),n=m);nodes.append(node)
            if h>=depth or m<2*leaf:return j
            x=X[ix];z=S[ix];tot=z.sum(0);best=0.;choice=None
            # Search real observable axes/cutpoints for a change in the residual outcome of doing vs not doing each repair.
            for k in range(x.shape[1]):
                a=x[:,k]
                if a.min()==a.max():continue
                order=np.argsort(a,kind='stable');sorted_x=a[order];pos=np.flatnonzero(sorted_x[:-1]<sorted_x[1:])+1;pos=pos[(pos>=leaf)&(pos<=m-leaf)]
                if not len(pos):continue
                if len(pos)>7:pos=pos[np.linspace(0,len(pos)-1,7).round().astype(int)]
                cum=np.cumsum(z[order],axis=0)[pos-1];res=cum-(pos/m)[:,None]*tot;gain=(res*res).sum(1)*m/(pos*(m-pos));ii=int(np.argmax(gain));g=float(gain[ii])
                if g>best+1e-10:
                    best=g;p=int(pos[ii]);choice=(k,float((float(sorted_x[p-1])+float(sorted_x[p]))/2),order,p)
            if choice is not None:
                k,cut,o,p=choice;left=branch(ix[o[:p]],v,h+1);right=branch(ix[o[p:]],v,h+1);node.update(field=int(k),cut=cut,left=left,right=right,contrast_gain=best)
            return j
        branch(np.arange(n),np.asarray(origin).ravel(),0);return cls(nodes)
    def predict(self,X):
        X=np.asarray(X);V=np.empty((len(X),len(self.nodes[0]['value'])));leaf=np.empty(len(X),int);stack=[(0,np.arange(len(X)))]
        while stack:
            j,ix=stack.pop();q=self.nodes[j]
            if not len(ix):continue
            if 'field' not in q:V[ix]=q['value'];leaf[ix]=j
            else:
                left=X[ix,q['field']]<=q['cut'];stack.extend([(q['left'],ix[left]),(q['right'],ix[~left])])
        return V,leaf
class Program:
    def __init__(self,mode,resp,first,gen):self.mode=mode;self.resp=resp;self.first=first;self.gen=gen
    @classmethod
    def empty(cls,mode):return cls(mode,Tree.zero(np.zeros(5) if mode=='scalar' else np.tile([1.,0,0,0],5)),Tree.zero([0.]),-1)
    def state(self):return dict(mode=self.mode,response=self.resp.nodes,first=self.first.nodes,gen=self.gen)
    @classmethod
    def load(cls,s):return cls(s['mode'],Tree(s['response']),Tree(s['first']),s['gen'])
    def start(self,pre):v,leaf=self.first.predict(pre);return (v[:,0]>0).astype(int),v[:,0],leaf
    def respond(self,pre,live,arr,nom):
        shp=pre.shape[:-1];xx=rfeatures(pre,live,self.mode);v,lf=self.resp.predict(xx.reshape(-1,xx.shape[-1]));dims=(5,) if self.mode=='scalar' else (5,4)
        p=v.reshape(shp+dims);s=p.copy() if self.mode=='scalar' else p[...,1]-p[...,2]-p[...,3]
        if self.mode!='open':
            # If the actual local default equals a requested literal, they are the same physical action.
            flat=s.reshape(-1,5);ii=np.flatnonzero(np.asarray(arr).ravel());flat[ii,np.asarray(nom).ravel()[ii]+1]=flat[ii,0]
        a=s.argmax(-1)-1
        if self.mode!='open':a=np.where(arr,a,-1)
        return a,p,lf.reshape(shp)
    @classmethod
    def fit(cls,mode,data,cfg,gen):
        if not data:return cls.empty(mode)
        pre,obs,arr,nom,g,bits,second=[np.concatenate([x[k] for x in data]) for k in ('pre','obs','arr','nom','g','bits','second')];cat=categories(bits,g);live=arr&~second[:,None];x=rfeatures(pre,obs,mode)[live];c=cat[live]
        if mode=='scalar':
            y=util(c);sig=np.c_[y[:,0],y[:,1:]-y[:,:1]];prior=np.zeros(5)
        else:
            p=eye(c,4);y=p.reshape(len(c),20);sig=np.concatenate((p[:,:1],p[:,1:]-p[:,:1]),1).reshape(len(c),20);prior=np.tile([1.,0,0,0],5)
        ret=cls(mode,Tree.fit(x,y,sig,prior,cfg),Tree.zero([0.]),gen);use=np.flatnonzero(second)
        if len(use):
            a,_,_=ret.respond(pre[use],obs[use],arr[use],nom[use]);q=util(cat[use])[np.arange(len(use))[:,None],np.arange(2),a+1];d=(q[:,1]-q[:,0])[:,None];ret.first=Tree.fit(pre[use,0],d,d,np.array([0.]),cfg)
        return ret
