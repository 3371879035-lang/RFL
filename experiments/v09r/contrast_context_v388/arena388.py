"""New paired applicability tests in the real V387 native environment, submitted before observing the alternative."""
from pathlib import Path
import os,sys,json,gzip
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[v]='1'
E=Path(__file__).resolve().parent;P7=E.parent/'contested_probe_v387';sys.path.insert(0,str(P7))
from arena387 import Common,D3,D4,D5,D6,rd,read,save,dump,utc,B,K,Counter,public,prev,M,np,Timing,context,value,Model,features,CATS,iq,starting,Learner as Legacy
from learner388 import Learner,purchases,paired,validation
from channels388 import bank
C=read(E/'contract.json');AR=tuple(C['arms']);ROLES=tuple(C['roles']);MODS=AR+('present',)
class Study(Common):
    def boot(self):
        h3=D3/'run1'/str(self.i);h4=D4/'run1'/str(self.i);h6=D6/'run1'/str(self.i);h7=P7/'run1'/str(self.i)
        wf=rd(h3/'frozen383.npz');ac=read(h3/'adopt.json');p4=read(h4/'frozen.json');ac4=read(h4/'adopt.json');f6=read(h6/'frozen386.json');f7=rd(h7/'frozen387.npz');ac7=read(h7/'adopt.json')
        self.m={};self.active={};self.p4={};self.ac4={};self.ref={};self.anchor={};self.ad7={};self.md={};self.credit=Counter();self.use={};arch=rd(E/'archive'/f'{self.i}.npz')
        for k in K:
            t=k+'_';m=Timing(wf[t+'wn'].shape[0],self.cfg)
            for nm in m.snapshot():setattr(m,nm,wf[t+nm])
            self.m[k]=m;self.active[k]=ac[t+'timing'];self.p4[k]=Model.restore(p4[t+'focus']);self.ac4[k]=ac4[t+'focus']
            self.ref[k]={r:f6[t+r] for r in ('relative','crossover','retained385')};self.ad7[k]=ac7[t+'inquire']
            self.anchor[k]=Legacy.restore({nm:f7[t+'inquire_'+nm] for nm in Legacy.fields});h={nm:arch[t+nm] for nm in ('x','h','c','a','g','y','id')}
            for ar in MODS:self.md[k,ar]=Learner(h,'c' if ar=='present' else 'h',self.cfg)
        self.freeze('initial')
    def freeze(self,stamp='frozen'):
        save(self.d/(stamp+'388.json'),{k+'_'+ar:m.pack() for (k,ar),m in self.md.items()})
    def block(self,ph,j):
        d=self.d/f'{j:03}_{ph}';d.mkdir();train=ph=='practice';blind=ph=='blind';cfg=self.cfg
        assert ph in ('practice','trial','blind')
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
            z.update(elig=elig,X=X,Z=Z,trip=trip,base3=v0,nom=nom,ops={},sel={},mix=mix)
            for nm,v in dict(ob3=ob,act=act,live=live,v383=raw,base3=v0,elig=elig,features=X,nom=nom,allow=allow,prior=mix,J=J,pre=pp['pre'][take],post=pp['post'][take]).items():late[t+nm]=v
            keys.update((*ky,int(v)) for ky,v in zip(trip,v0))
            base,ops=starting(self.ref[k],Z,allow,mix,cfg['prior_mass']);prior=self.anchor[k].predict(X,base,allow);bv=prior['v']
            # Only completed earlier public readings and the prior action on exactly this route; no scheduler internals.
            p0=[];p1=[];aa0=[]
            for index in elig:
                ep=pool3[trip[index]];rr=ep.trace
                assert len(rr)==3
                p0.append([*rr[0].at.x,rr[0].at.base]);p1.append([*rr[1].at.x,rr[1].at.base]);aa0.append(rr[0].at.action)
            H=bank(p0,p1,aa0);Q=bank(z['ob2'][elig],ob[elig],act[elig]);data=dict(x=X,h=H,c=Q,g=g[elig],id=before['root'][elig]);z.update(data=data,bv=bv)
            late[t+'early_bank']=H;late[t+'present_bank']=Q;late[t+'legacy_heads']=base;late[t+'bv']=bv
            preds={};choices={r:ops['retained385'] for r in ('current','retained387')};choices['fixed387']=prior['choice'];choices['retained387']=prior['choice'] if self.ad7[k] else choices['current']
            for role in (*MODS,'pooled'):
                m=self.md[k,'contrast' if role=='pooled' else role];v,c=m.predict(H,Q,data['g'],bv,allow,role=='pooled');preds[role]=v;choices[role]=c;late[t+role+'_v']=v
            z['ops']=choices
            for role,c in choices.items():late[t+role+'_candidate']=c
            if train:
                for ar in AR:
                    m=self.md[k,ar];self.credit[k,ar]+=cfg['deposit'];budget=int(self.credit[k,ar]);sel,ac,reason,design=purchases(ar,m,data,allow,lot[elig],tie[elig],budget//cfg['max_route'])
                    duos=paired(m,data,sel,ac,design);z['sel'][ar]=sel,ac,duos
                    for nm,v in dict(sel=sel,a=ac,reason=reason,design=design,duos=duos,credit=budget).items():late[t+ar+'_'+nm]=v
                    if ar=='contrast':dq=paired(self.md[k,'present'],data,sel,ac);late[t+'present_duos']=dq;z['present_pairs']=dq
                    keys.update((*trip[elig[sl]],int(v)) for sl,v in zip(sel,ac))
            else:
                for role,c in choices.items():
                    keys.update((*trip[elig[sl]],int(v)) for sl,v in enumerate(c) if v>=0)
                    if blind:late[t+role+'_retained']=c if self.use[k,role] else choices['current']
                if blind:
                    for ar in MODS:late[t+ar+'_verify']=validation(self.md[k,ar],data,allow)
        save(d/'issued_rules.json',{k+'_'+ar:md.cards for (k,ar),md in self.md.items()})
        dump(d/'predictions_before_outcomes.npz',late)
        if blind: # Measurement alternatives only after seal, never sent to actors or fitted.
            for z in di.values():
                for l,nom in zip(z['elig'],z['nom']):keys.update((*z['trip'][l],a) for a in range(4) if a!=nom)
        out={}
        with gzip.open(d/'routes.jsonl.gz','xt',encoding='utf8',compresslevel=1) as fs:
            for key in sorted(keys):
                l,e,u,v=key;ky=key[:3];ep=pool3.pop(ky) if ky in pool3 else step2(*ky)[0]
                if v>=0:assert ep.live and v!=ep.public()[1];ep.when=3;ep.move=v
                te=ep.finish();z=int(te.result);path=[[[int(i) for i in a[0]],int(a[1]),int(a[2])] for a in B.p.compact(te)]
                assert len(path)<=cfg['max_route'];out[key]=(z,len(path),path);fs.write(json.dumps([*key,z,path],separators=(',',':'))+'\n');bill.update(routes=1,route_steps=len(path))
        assert not pool3 and not pool
        scores={};end={}
        for k in K:
            t=k+'_';z=di[k];ix0=z['elig'];gg=g[ix0];trips=z['trip'];Y0=np.array([out[(*ky,int(v))][0] for ky,v in zip(trips,z['base3'])],int);end[t+'base_z']=Y0;scores[k]={}
            def pairout(rows,aa):
                l0=ix0[rows];res=[out[(*trips[l],int(v))] for l,v in zip(l0,aa)];a=np.array([ab[:2] for ab in res],int).reshape(-1,2)
                return a,value(Y0[l0],a[:,0],gg[rows]),res
            if train:
                for ar,(sel,ac,duos) in z['sel'].items():
                    ab,y,res=pairout(sel,ac);cost=ab[:,1];t1=t+ar+'_'
                    self.credit[k,ar]-=int(cost.sum());assert self.credit[k,ar]>=0
                    for nm,v in dict(z=ab[:,0],y=y,steps=cost,remaining=int(self.credit[k,ar]),root=z['data']['id'][sel]).items():end[t1+nm]=v
                    self.md[k,ar].confirm(z['data'],z['bv'],sel,ac,y,duos)
                    if ar=='contrast':self.md[k,'present'].confirm(z['data'],z['bv'],sel,ac,y,z['present_pairs'])
                if (j+1)%cfg['epoch']==0:
                    for ar in MODS:self.md[k,ar].discover()
            else:
                ll=np.arange(len(ix0));yy={}
                for r,c in z['ops'].items():
                    both,y,_=pairout(ll,c);yy[r]=y;end[t+r+'_z']=both[:,0];end[t+r+'_y']=y;scores[k][r]=int(y.sum())
                if blind:
                    for r in ROLES:end[t+r+'_used_y']=yy[r] if self.use[k,r] else yy['current']
                    yz=np.empty((len(ix0),4),int)
                    for a in range(4):yz[:,a]=pairout(ll,np.where(z['nom']==a,-1,a))[0][:,0]
                    end[t+'measured_z']=yz
        dump(d/'terminal.npz',end)
        if train and (j+1)%cfg['epoch']==0:self.freeze(f'epoch_{j+1:03}')
        ff=P['f'];at={int(v):jj for jj,v in enumerate(ff['at'])};eligible=set(ix);tail=[];over=0
        for pos,root in enumerate(P['ids']):
            hid=at.get(pos);ep=ff['ep'][pos]
            if hid in eligible:over+=len(ep.trace);continue
            if hid is None:
                tm=ff['ts'][pos];u=None if tm<0 else B.path_key(tm,ff['s0'][pos] if tm==0 else ff['s1'][pos])
            else:u=(1,int(P['a'][hid])) if P['orig'][hid] else None
            if u is not None:over+=len(ep.trace);ep=B.p.Port(*self.native_args(root),when=u[0],move=u[1])
            te=ep.finish();tail.append([root,int(te.result),len(te.trace)])
        tail=np.asarray(tail,int).reshape(-1,3);dump(d/'tail.npz',dict(root_z_steps=tail));bill.update(prefix=over,tail_steps=int(tail[:,2].sum()),steps=bill['route_steps']+over+int(tail[:,2].sum()));self.free(P);save(d/'done.json',dict(physical=bill,scores=scores));return bill,scores
