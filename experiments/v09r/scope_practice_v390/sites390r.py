"""Unchanged upstream and legal opportunity construction from arena390. Exposes no terminal before new choices."""
from arena390 import *
class SiteStream(Study):
    def public_priors(self):
        fam=P8/'run1'/str(self.i);h3=D3/'run1'/str(self.i);h4=D4/'run1'/str(self.i);h6=D6/'run1'/str(self.i);h7=P7/'run1'/str(self.i)
        f3=rd(h3/'frozen383.npz');a3=read(h3/'adopt.json');f4=read(h4/'frozen.json');a4=read(h4/'adopt.json');f6=read(h6/'frozen386.json');f7=rd(h7/'frozen387.npz');a7=read(h7/'adopt.json');fo=read(fam/'frozen388.json')
        self.m={};self.active={};self.p4={};self.ac4={};self.ref={};self.anchor={};self.ad7={};self.old={};self.br={};self.use={k:False for k in K}
        for k in K:
            t=k+'_';m=Timing(f3[t+'wn'].shape[0],self.cfg)
            for nm in m.snapshot():setattr(m,nm,f3[t+nm])
            self.m[k]=m;self.active[k]=a3[t+'timing'];self.p4[k]=Model.restore(f4[t+'focus']);self.ac4[k]=a4[t+'focus']
            self.ref[k]={r:f6[t+r] for r in ('relative','crossover','retained385')};self.ad7[k]=a7[t+'inquire'];self.anchor[k]=Legacy.restore({nm:f7[t+'inquire_'+nm] for nm in Legacy.fields});self.old[k]=Old.restore(fo[t+'contrast']);self.br[k]=Beliefs(dict(self.cfg,n_terms=4,ridge=6))

        self.ad9=read(P9/'run1'/str(self.i)/'adopt.json');f9=read(P9/'run1'/str(self.i)/'frozen.json')
        for k in K:
            for ar,h in self.br[k].h.items():h.co=f9[k]['hypotheses'][ar]
            for ar,h in self.br[k].tr.items():h.w=np.asarray(f9[k]['trust'][ar]['w'])
    def public_sites(self,ph,j):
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
        return sites,P,dict(screened=len(opened),upstream=n,inherited_reads=int(h['reads']),additional_reads=int(new.sum()))
