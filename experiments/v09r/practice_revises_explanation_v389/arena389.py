"""New real practice; natural prefix dispatch is inherited verbatim from arena388i2, up to the eligible menu."""
from pathlib import Path
import sys,os,json,gzip
E=Path(__file__).resolve().parent;P8=E.parent/'contrast_context_v388';sys.path.insert(0,str(P8))
from arena388i2 import Factor,pub
from arena388 import Common,D3,D4,D6,P7,rd,read,save,dump,utc,B,K,Counter,public,prev,M,np,Timing,context,Model,features,CATS,iq,Legacy,starting
from learner388 import Learner as Old,key as oldkey
from channels388 import side,yval
from learner389 import Beliefs,encode,design,menu
C=read(E/'contract.json');ROLES=C['roles']
def receipt_arrays(trace,receipt):
    return [p[0]+[p[1]] for p in trace[:4]],[e[1] for e in receipt[:3]],[e[2] for e in receipt[:3]]
def jj(a):return np.asarray(a).tolist()
def signY(b,z,g):return -1 if b&~z else int(bool((z&~b)&g))
class Study(Factor):
    def boot(self):
        fam=P8/'run1'/str(self.i);h3=D3/'run1'/str(self.i);h4=D4/'run1'/str(self.i);h6=D6/'run1'/str(self.i);h7=P7/'run1'/str(self.i)
        f3=rd(h3/'frozen383.npz');a3=read(h3/'adopt.json');f4=read(h4/'frozen.json');a4=read(h4/'adopt.json');f6=read(h6/'frozen386.json');f7=rd(h7/'frozen387.npz');a7=read(h7/'adopt.json');fo=read(fam/'frozen388.json')
        self.m={};self.active={};self.p4={};self.ac4={};self.ref={};self.anchor={};self.ad7={};self.old={};self.br={};self.use={k:False for k in K}
        for k in K:
            t=k+'_';m=Timing(f3[t+'wn'].shape[0],self.cfg)
            for nm in m.snapshot():setattr(m,nm,f3[t+nm])
            self.m[k]=m;self.active[k]=a3[t+'timing'];self.p4[k]=Model.restore(f4[t+'focus']);self.ac4[k]=a4[t+'focus']
            self.ref[k]={r:f6[t+r] for r in ('relative','crossover','retained385')};self.ad7[k]=a7[t+'inquire'];self.anchor[k]=Legacy.restore({nm:f7[t+'inquire_'+nm] for nm in Legacy.fields});self.old[k]=Old.restore(fo[t+'contrast']);self.br[k]=Beliefs(self.cfg)
        self.warm();self.freeze('initial')
    def anchor_values(self,k,O,Q,A,g):
        O=np.asarray(O,int).reshape(-1,4,10);Q=np.asarray(Q,int).reshape(-1,3);A=np.asarray(A,int).reshape(-1,3);g=np.asarray(g,int)
        t=encode(O,Q,A);x=features(g,O[:,2],Q[:,2],O[:,3],A[:,2]);nom=O[:,3,9];pp=self.p4[k].predict(x,nom);allow=((pp['pre']@CATS)<=0)&((pp['post']@CATS)<=0)&(np.arange(4)!=nom[:,None])
        base,ops=starting(self.ref[k],iq.features(x),allow,pp['mix'],self.cfg['prior_mass']);pr=self.anchor[k].predict(x,base,allow);old,_=self.old[k].predict(t[:,:38],t[:,38:76],g,pr['v'],allow)
        old[np.arange(len(t)),nom]=0.;inc=ops['retained385'];ret=pr['choice'] if self.ad7[k] else inc
        return t,nom,old,allow,inc,ret
    def warm(self):
        rows={k:[] for k in K};paths=sorted((P8/'irun1'/str(self.i)).glob('*_practice'));assert len(paths)==2
        for p in paths:
            iss=read(p/'issued.json')['experiments'];actual=read(p/'actual.json')['receipts'];assert len(iss)==len(actual)
            with gzip.open(p/'factor_routes.jsonl.gz','rt',encoding='utf8') as f:z={tuple(ky):(v,tr,rc) for ky,v,tr,rc in map(json.loads,f)}
            for ins,obs in zip(iss,actual):
                k=ins['k'];a=ins['a'];g=ins['goal'];rr=[]
                for u in (-1,ins['rand']):
                    ky=(ins['root'],u,ins['q1'],ins['q2']);b,tr,rc=z[ky+(-1,)];v,_,_=z[ky+(a,)];rr.append((receipt_arrays(tr,rc),b,v))
                yy=[signY(b,v,g) for _,b,v in rr];assert yy==obs['rand']['y']
                if min(len(s[0][0]) for s in rr)<4:continue
                rows[k].append((ins['root'],a,g,rr[0][0],rr[1][0],*yy))
        out={}
        for k,rs in rows.items():
            if not rs:continue
            ids,a,g,obs0,obs1,y0,y1=map(list,zip(*rs));a=np.asarray(a);g=np.asarray(g);ii=np.arange(len(rs));tt=[]
            for o in (obs0,obs1):
                st,q,e=zip(*o);v,nom,pr,*_=self.anchor_values(k,st,q,e,g);tt.append((v,nom!=a,pr[ii,a]))
            T0,ok0,p0=tt[0];T1,ok1,p1=tt[1]
            self.br[k].hist.extend(zip(T0,T1,ok0,ok1,p0,p1,y0,y1,g,a));self.br[k].fit()
            for nm,val in dict(root=ids,t0=T0,t1=T1,e0=ok0,e1=ok1,b0=p0,b1=p1,y0=y0,y1=y1,g=g,a=a).items():out[k+'_'+nm]=np.asarray(val)
        dump(self.d/'historical_practice.npz',out)
    def freeze(self,stamp):
        save(self.d/(stamp+'.json'),{k:m.pack() for k,m in self.br.items()})
    def open_prefix(self,root,qs):
        ep=B.p.Port(*self.native_args(root),when=-1,move=None);obs=[];qc=[];ex=[]
        for j,u in enumerate(qs):
            if not ep.live:break
            o,nom=ep.public();obs.append([*o,nom]);v=int(nom if u<0 else u);ep.when=j;ep.move=None if v==nom else v;ep.step();rc=ep.receipt
            assert rc['submitted']==v and rc['executed']==ep.trace[-1].at.action
            qc.append(v);ex.append(int(rc['executed']))
        if ep.live:o,nom=ep.public();obs.append([*o,nom])
        return obs,qc,ex
    def block(self,ph,j):
        d=self.d/f'{j:03}_{ph}';d.mkdir();train=ph=='practice';blind=ph=='blind';cfg=self.cfg
        with open(os.devnull,'w') as log:self.f=log;P=self.frame(ph,j);h=self.early_inputs(P,j,ph,d)
        ix=h['ix'];n=len(ix);ii=np.arange(n);g=h['goal'];pub1=public(P,ix);h1=prev.frame(pub1['arr']);before=rd(d/'before.npz');rng=h['rng']
        order=rng.permutation(n);rand=rng.random(n);fu=rng.random(n);di={};union=np.zeros(n,bool);s1=dict(order=order,rand=rand,fake=fu)
        for k in K:
            t=k+'_';xx=h['x'][k];e=(h['b'][k]^(M.score(xx,h['p'][k],self.early[k])>0)).astype(int);bc=np.array([self.bk[k].get(prev.sig(v,u,o),np.zeros(3,int)) for v,u,o in zip(xx,g,pub1['offer'])])
            core=np.c_[xx,e,np.eye(4)[pub1['offer']],h1,(bc[:,0]>0)&(bc[:,2]>0),np.log1p(bc.sum(1))]
            pen=self.policy[k].propose(core,g,before[t+'loc_q'],order,rand,fu);union|=pen.ask;di[k]=dict(core=core,pen=pen);s1[t+'core']=core;s1[t+'ask']=pen.ask
        dump(d/'before_read.npz',s1);paid=h['notice'].copy();new=union&(paid<0);paid[new]=self.notice(P,ix,new)[new];early={}
        for k in K:
            t=k+'_';z=di[k];pen=z['pen'];pl=self.policy[k].commit(pen,paid[pen.ask]);z.update(pl=pl,e=pl['early_offer'],cmd=pl['command'])
            early[t+'paid']=np.where(pen.ask,paid,-1);early[t+'e']=z['e'];early[t+'cmd']=z['cmd']
        dump(d/'early.npz',early);ob2={};pool={};pool3={};seen={}
        def at2(l,e):
            key=int(l),int(e)
            if key not in ob2:
                ep=self.reach(P,ix[l],int(e));v=ep.public();ob2[key]=[*v[0],v[1]];pool[key]=ep
            return ob2[key]
        def step2(l,e,u):
            key=l,e;ep=pool.pop(key) if key in pool else self.reach(P,ix[l],e);ep.when=2;ep.move=None if u==ob2[key][9] else u;ep.step()
            actual=int(ep.receipt['executed']);assert ep.receipt['submitted']==u and actual==ep.trace[-1].at.action
            if ep.live:v=ep.public();ob=[*v[0],v[1]]
            else:ob=[-1]*10
            return ep,(ob,actual,bool(ep.live))
        t2={}
        for k in K:
            t=k+'_';z=di[k];cmd=z['cmd'];ob=np.asarray([at2(l,e) for l,e in enumerate(z['e'])]);nat=np.full(n,-1,int);local=np.zeros((n,5,3))
            for f in (0,1):
                idx=ii[(cmd==2)==bool(f)]
                if len(idx):nat[idx],local[idx]=self.branch(k,z['core'][idx],g[idx],f,ob[idx])
            ans=self.policy[k].respond(z['pl'],ob,nat,local);base=np.where(ans==0,ob[:,9],ans-1);x=context(z['core'],g,z['e'],cmd,base,ob,local);b=self.m[k].begin(x,base)
            w=b['when'] if self.active[k] else np.zeros(n,int);imm=(w==1)&(b['now']>0);u=np.where(imm,b['now']-1,base)
            z.update(x=x,b=b,w=w,imm=imm,req=u,ob2=ob)
            for nm,v in dict(ob2=ob,nat=nat,local=local,base=base,x=x,when=w,imm=imm,req2=u).items():t2[t+nm]=v
        dump(d/'t2_issued.npz',t2)
        lot=rng.random(n);tie=rng.random((n,4));fold=rng.integers(5,size=n)
        late=dict(lot=lot,tie=tie,fold=fold);keys=set();bill=Counter(opened=len(P['ids']),upstream_sites=n,inherited_reads=h['reads'],incremental_v382_reads=int(new.sum()))
        sites={}; opened=set(map(int,P['ids'])); prefix_steps=0
        for k in K:
            t=k+'_';z=di[k];trip=[(int(l),int(e),int(u)) for l,(e,u) in enumerate(zip(z['e'],z['req']))]
            for key in trip:
                if key not in seen:pool3[key],seen[key]=step2(*key)
            rec=[seen[ky] for ky in trip];ob=np.array([a for a,_,_ in rec]);act=np.array([a for _,a,_ in rec]);live=np.array([v for _,_,v in rec])
            v0=np.full(n,-1,int);li=ii[z['w']==2]
            if len(li):
                sub={a:v[li] for a,v in z['b'].items()};v0[li]=self.m[k].arrived(z['x'][li],sub,ob[li],live[li],act[li])['receipt']-1
            assert not ((v0>=0)&(v0==ob[:,9])).any()
            elig=ii[live&~z['imm']&(v0<0)];nom=ob[elig,9];X=features(g[elig],z['ob2'][elig],z['req'][elig],ob[elig],act[elig])
            raw=v0.copy();pp=self.p4[k].predict(X,nom);oc=pp['choose'] if self.ac4[k] else np.full(len(elig),-1,int);v0[elig]=oc
            allow=((pp['pre']@CATS)<=0)&((pp['post']@CATS)<=0)&(np.arange(4)!=nom[:,None]);take=(oc<0)&allow.any(1);elig=elig[take];X=X[take];nom=nom[take];allow=allow[take];mix=pp['mix'][take];J=pp['j'][take];Z=iq.features(X)
            O=[];Q=[];A=[];ids=before['root'][elig].astype(int);raws=[]
            for l in elig:
                ep=pool3[trip[l]];tr=pub(ep);o=[v[0]+[v[1]] for v in tr]+[ob[l].tolist()]
                q=[o[0][9],int(P['a'][ix[l]]) if z['e'][l] else o[1][9],int(z['req'][l])];a=[int(v[2]) for v in tr]
                O.append(o);Q.append(q);A.append(a);raws.append((int(ids[len(O)-1]),-1,q[1],q[2]))
            g0=g[elig];t,nom,old,menu0,inc,ret=self.anchor_values(k,O,Q,A,g0);assert np.array_equal(menu0,allow)
            vs,acts,gs=self.br[k].decisions(t,g0,nom,old,allow,inc,ret)
            sites[k]=dict(ids=ids,g=g0,t=t,nom=nom,prior=old,allow=allow,v=vs,acts=acts,gs=gs,O=O,Q=Q,A=A,ky=raws)
        from tickets389 import experiment
        out=experiment(self,sites,d,rng,ph,j)
        out['screened']=len(opened);out['common_upstream_sites']=n;out['inherited_reads']=int(h['reads']);out['new_read_prefixes']=int(new.sum())
        self.free(P);save(d/'done.json',out);return out
