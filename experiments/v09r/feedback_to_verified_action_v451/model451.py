from pathlib import Path
import sys, os
HERE=Path(__file__).resolve().parent
V450=HERE.parent/'practice_purchase_v450'
sys.path.insert(0,str(V450))
import practice450 as p
from practice450 import np,torch,nn,tf,fn,N,BUD
OLD=V450/'run_14h_20261210'/'checkpoints'/'final.pt'
SEED=4511210
START={'train':8300451000000,'blind':8700451000000,'smoke_train':9100451000000,'smoke_blind':9500451000000}
RECEIPT=37+39+4
WIDTH=279+2*RECEIPT
ARMS=['full','ordinary','same_questions_masked','no_price','stop_after_first','same_questions_old_nom','old_self','old_ordinary','old_ordinary_after_prefix','old_direct']
class Source(p.Source):
    def __init__(self,i,part,out):
        self.i=i;self.seed=SEED;self.tag='blind' if 'blind' in part else 'trial'
        E=p.E; cfg=p.rd(E.old.ev.S4/'run1'/'start.json')['cfg']
        cfg['seed']=SEED;cfg['starts'][self.tag]=START[part];self.cfg=cfg
        self.S,self.lib,self.ip,self.early,self.late=E.old.ev.sameC((cfg,out/'world'),i,None)
        self.ag={k:E.old.ev.Learner(E.old.ev.V5/'feedback_v405',i,k) for k in 'UT'}
        self.pr={k:E.old.ev.oldmodel(i,k) for k in 'UT'};self.stuff=p.old.tools447()
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.body=nn.Sequential(nn.Linear(WIDTH,96),nn.LayerNorm(96),nn.SiLU(),nn.Linear(96,64),nn.SiLU())
        self.out=nn.Linear(64,4);nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)
    def forward(self,x,b):
        z=self.out(self.body(x))
        # Prior is an input offset, not a training label. Last two outputs regress signed differences.
        return torch.stack([b[:,0]+z[:,0],2*torch.tanh(b[:,1]+z[:,1]),b[:,2]+z[:,2],b[:,3]+z[:,3]],-1)
def save(file,net,price,steps):
    with file.open('xb') as f:torch.save(dict(model=net.state_dict(),price=price,steps=steps),f)
class Policy:
    def __init__(self,desk,old,net,price,note):
        self.d=desk;self.h=desk.H;self.old=old;self.net=net;self.price=price;self.note=note
        self.init=(self.h.w,0,());self.cache={};self.seals={}
    def ask(self,st,q,route='full'):
        return self.d.ask(st,q,'v451',route)[0]
    @torch.inference_mode()
    def view(self,st):
        w,b,seq=st
        if seq in self.cache:return self.cache[seq]
        H=self.h;Q=self.d.public_quote(st);g=self.old.gain(Q.ft)
        mem=np.zeros((2,RECEIPT),'f4')
        for i,(q,s,d,route,c) in enumerate(seq):
            read=route=='full';z=np.arcsinh(self.d.memo[(100+i,q)][1].astype('f4')) if read else np.zeros(39,'f4')
            mem[i]=np.r_[self.d.A[q],z,d/2 if read else 0,c/42,1,read]
        x=np.column_stack([Q.ft,np.broadcast_to(mem.ravel(),(N,2*RECEIPT))]).astype('f4')
        budget=np.maximum(0,1-(b+np.arange(1,5)[:,None]*H.c)/BUD)
        util=(w@H.base).reshape(4,N)*budget;k=util.argmax(0);ii=np.arange(N)
        probs=np.stack([w@P[:,:,(2*j+1):].sum(-1) for j,P in enumerate(H.powers) if j])
        pr=probs[k,ii].clip(1e-6,1-1e-6)
        v=(util[k,ii]/pr/2).clip(-.999999,.999999)
        aux=np.column_stack([np.log(pr/(1-pr)),np.arctanh(v),g,H.c/BUD]).astype('f4')
        out=self.net(tf(x),tf(aux));pa=torch.sigmoid(out[:,0]).numpy()
        out=out.numpy();score=pa*out[:,1];score[~Q.legal]=-np.inf;score[H.F]=0.
        n=int(score.argmax())
        v=dict(x=x,b=aux,Q=Q,oldgain=g,nom=n,score=score,gain=out[:,2],cost=out[:,3],legal=np.flatnonzero(Q.legal))
        self.cache[seq]=v;return v
    def question(self,st,arm):
        a=self.view(st);Q=a['Q'];legacy=arm.startswith('old')
        if arm in ('old_ordinary_after_prefix','old_ordinary'):opts=np.array([Q.lead])
        elif arm=='ordinary':opts=np.array([a['nom'] if a['nom']!=self.h.F else Q.lead])
        else:opts=a['legal']
        val=a['oldgain'] if legacy else a['gain']-(0 if arm=='no_price' else self.price)*a['cost']
        q=int(opts[np.argmax(val[opts])])
        return q if val[q]>0 else -1,q,float(val[q])
    def seal(self,st,n):
        w,b,seq=st;k=(seq,n);F=self.h.F
        if k in self.seals:return self.seals[k]
        c0=b;ds=[]
        if n!=F:
            for i in range(p.CHECKS):
                if i and not self.h.gate(w,n,b,sum(ds),p.CHECKS-i):break
                d,z,c=self.d.buy(130+i,n);b+=c;ds.append(d)
                w=self.h.update(w,n,self.h.symbol(z,d),'full')
        a=n if sum(ds)>0 else F
        assert b<=BUD
        out=(int(n),int(a),int(b),int(c0),len(ds),int(sum(ds)))
        self.seals[k]=out
        self.note('seal451',[seq,out,ds]);return out
    def after(self,st,arm):
        return self.seal(st,self.view(st)['Q'].nom if arm.startswith('old') else self.view(st)['nom'])
    def forced(self,st,seq,mode):
        for q in seq:st=self.ask(st,q,mode)
        return st
    def path(self,st,arm):
        q=-1
        if len(st[2])==1:
            q,_,_=self.question(st,arm)
            if q>=0:st=self.ask(st,q)
        return self.after(st,arm),q,st
def options(rng,legal,choices,extra):
    known=list(dict.fromkeys(int(v) for v in choices if v in legal))
    rem=[int(v) for v in rng.permutation(legal) if v not in known]
    return known+rem[:extra]
def train_case(P,rng):
    H=P.h;F=H.F;st=P.init;a0=P.view(st)
    qfirst,_,_=P.question(st,'old_self')
    prefix_native=True
    # Explore a different paid history in a subset of training cases only.
    if rng.random()<.25:
        q=int(rng.choice(a0['legal']));prefix_native=q==qfirst
    else:q=qfirst
    if q>=0:st=P.ask(st,q)
    a=P.view(st);sealed=[];nrows=[];qrows=[];seen={}
    def nominated(t,extra):
        key=t[2]
        if key in seen:return seen[key]
        v=P.view(t);opts=options(rng,v['legal'],[v['nom'],v['Q'].nom,v['Q'].lead],extra)
        for i in opts:
            o=P.seal(t,i);sealed.append(o);nrows.append((v,i,o))
        o=P.after(t,'full');sealed.append(o);seen[key]=o
        return o
    stop=nominated(st,3); selected=stop; ref=stop
    if q>=0:
        qs,top,_=P.question(st,'full');qo,ot,_=P.question(st,'old_ordinary_after_prefix')
        _,nt,_=P.question(st,'ordinary');_,zp,_=P.question(st,'no_price')
        menu=options(rng,a['legal'],[top,ot,nt,zp],2)
        for j in menu:
            t=P.ask(st,j);o=nominated(t,2);qrows.append((a,j,o,stop))
            if j==qs:selected=o
            if j==qo:ref=P.after(t,'old_ordinary_after_prefix');sealed.append(ref)
        if qo<0:ref=P.after(st,'old_ordinary_after_prefix');sealed.append(ref)
    else:
        ref=P.after(st,'old_ordinary_after_prefix');sealed.append(ref)
    # Nothing from independent application is read until all nominations and confirmations are sealed.
    P.note('train_forks451',[qfirst,q,prefix_native,[(i,o) for _,i,o in nrows],[(j,o,s) for _,j,o,s in qrows],selected,ref])
    fut=P.d.future([o[1] for o in sealed],16).mean(0)
    def J(o):return float((1-o[2]/BUD)*fut[o[1]])
    def pack(rows,types):
        return [(v['x'][j],v['b'][j],*t) for v,j,t in types(rows)]
    nr=pack(nrows,lambda ls:((v,j,(float(o[1]!=F),J(o))) for v,j,o in ls))
    qr=pack(qrows,lambda ls:((v,j,(J(o)-J(s),(o[2]-s[2])/BUD)) for v,j,o,s in ls))
    return nr,qr,((selected[2]-ref[2])/BUD if prefix_native else None)
def blind_case(P):
    st=P.init;prefix,_,_=P.question(st,'old_self')
    st1=P.ask(st,prefix) if prefix>=0 else st
    full,q2,st2=P.path(st1,'full');paid=[s[0] for s in st2[2]]; masked=P.forced(st,paid,'unread')
    origq,_,_=P.question(st,'old_ordinary');origst=P.ask(st,origq) if origq>=0 else st
    rr={'full':(full,q2),'same_questions_masked':(P.after(masked,'full'),q2),
        'same_questions_old_nom':(P.after(st2,'old_self'),q2),
        'stop_after_first':(P.after(st1,'full'),-1),'old_direct':(P.after(st,'old_self'),-1)}
    routes={k:[q for q in paid] for k in ('full','same_questions_masked','same_questions_old_nom')}
    routes['stop_after_first']=paid[:1];routes['old_direct']=[]
    for arm,z in [('ordinary',st1),('no_price',st1),('old_self',st1),('old_ordinary',origst),('old_ordinary_after_prefix',st1)]:
        o,q,end=P.path(z,arm);rr[arm]=(o,q);routes[arm]=[s[0] for s in end[2]]
    nom_full=P.view(st1)['nom'];nom_mask=nom_full;qm=q2
    if prefix>=0:
        z=P.ask(st,prefix,'unread');nom_mask=P.view(z)['nom'];qm=P.question(z,'full')[0]
    forecast=np.zeros(4,'f4')
    if prefix>=0:
        _,j,netvalue=P.question(st1,'full');v=P.view(st1)
        forecast[:]=[j,v['gain'][j],BUD*v['cost'][j],netvalue]
    P.note('blind_sealed451',[{a:[rr[a],routes[a]] for a in ARMS},[prefix,q2,qm,nom_full,nom_mask],forecast])
    y=P.d.future([rr[a][0][1] for a in ARMS],32)
    return np.array([list(rr[a][0])+[len(routes[a]),next(iter(routes[a]),-1),rr[a][1]] for a in ARMS],'i2'),y[:,[rr[a][0][1] for a in ARMS]].T,np.array([prefix,q2,qm,nom_full,nom_mask],'i2'),forecast
