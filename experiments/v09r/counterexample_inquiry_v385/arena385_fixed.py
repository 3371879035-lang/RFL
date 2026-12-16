"""Whole incumbent plus a feedback-generated, separately tried third decision."""
from pathlib import Path
import sys,os,json,gzip
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[v]='1'
E=Path(__file__).resolve().parent;D4=E.parent/'keep_challenge_v384';D3=E.parent/'receipt_timing_v383';sys.path[:0]=[str(D4),str(D3)]
from arena383 import Study as Common,rd,read,save,dump,utc,B,K,Counter,public,prev,M,np
from learn383 import Timing,context,value
from learn384 import Model,features,CATS
import inquiry385_fixed as iq
from history385 import concat,load_history
C=read(E/'contract_fixed.json');AR=tuple(C['arms']);ROLES=tuple(C['roles'])
class Study(Common):
    def boot(self,src):
        h3=D3/'run1'/str(self.i);h4=src/str(self.i);wf=rd(h3/'frozen383.npz');ac=read(h3/'adopt.json');p4=read(h4/'frozen.json');ac4=read(h4/'adopt.json')
        self.m={};self.active={};self.p4={};self.ac4={};self.lib={};self.hyp={};self.data385={};self.credit385=Counter();self.use385={}
        hist=load_history(h4,K,value);initial={}
        for k in K:
            t=k+'_';m=Timing(wf[t+'wn'].shape[0],self.cfg)
            for nm in m.snapshot():setattr(m,nm,wf[t+nm])
            self.m[k]=m;self.active[k]=ac[t+'timing'];self.p4[k]=Model.restore(p4[t+'focus']);self.ac4[k]=ac4[t+'focus']
            for nm,v in zip(('X','A','Y','M','root'),hist[k]):initial[t+nm]=v
            for ar in AR:
                self.lib[k,ar]=[];self.data385[k,ar]=[hist[k]]
        dump(self.d/'initial_history.npz',initial)
    def reg(self,j):
        for k in K:
            for ar in AR:self.hyp[k,ar]=iq.discover(concat(self.data385[k,ar]))
        save(self.d/f'epoch_{j:03}_before.json',self.packed(self.hyp))
    def close_epoch(self,j):
        save(self.d/f'epoch_{j:03}_after.json',self.packed(self.hyp))
        for key,qs in self.hyp.items():self.lib[key].append(qs)
    def packed(self,table):return {k+'_'+ar:v for (k,ar),v in table.items()}
    def freeze(self):save(self.d/'frozen385.json',dict(library=self.packed(self.lib),latest=self.packed(self.hyp)))
    def block(self,ph,j):
        d=self.d/f'{j:03}_{ph}';d.mkdir();train=ph=='practice';blind=ph=='blind';cfg=self.cfg
        if train and j%cfg['epoch']==0:self.reg(j)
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
            if train:
                for ar in AR:
                    key=k,ar;self.credit385[key]+=cfg['deposit'];budget=int(self.credit385[key])
                    sel,aa,pair,dire=iq.trials(ar,self.hyp[key],Z,X,allow,J,mix,tie[elig],lot[elig],budget//cfg['max_route'])
                    assert len(set(sel))==len(sel) and allow[sel,aa].all()
                    z['sel'][ar]=sel,aa,pair,dire
                    for nm,v in dict(sel=sel,a=aa,pair=pair,side=dire,credit=budget).items():late[t+ar+'_'+nm]=v
                    keys.update((*trip[elig[l]],int(v)) for l,v in zip(sel,aa))
            else:
                for r in ROLES:
                    if r=='unverified':c=iq.guess(self.hyp[k,'group'],Z,allow)
                    else:
                        ar=r if r in AR else 'group';mode=r if r in ('terminal_only','pooled') else 'joint'
                        c,est,cover=iq.act(self.lib[k,ar],Z,allow,mix,cfg['prior_mass'],mode);late[t+r+'_estimate']=est;late[t+r+'_cover']=cover
                    z['ops'][r]=c;late[t+r+'_candidate']=c
                    keys.update((*trip[elig[l]],int(v)) for l,v in enumerate(c) if v>=0)
                    if blind:late[t+r+'_retained']=c if self.use385[k,r] else np.full(len(c),-1,int)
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
                for ar,(sel,aa,pai,sides) in z['sel'].items():
                    key=k,ar;av,y,res=pairout(sel,aa);sp=int(av[:,1].sum());self.credit385[key]-=sp;assert self.credit385[key]>=0
                    marks=np.array([iq.markers(out[(*trips[l],-1)][2],v[2]) for l,v in zip(ix0[sel],res)],bool).reshape(-1,len(iq.MN));ids=before['root'][ix0[sel]];jbf=np.zeros(len(y));ybf=jbf.copy();membership=np.full(len(y),-1,int)
                    for a,card in enumerate(self.hyp[key]):
                        use=aa==a
                        if card is None or not use.any():continue
                        uu=sel[use];ss,mm,lj,ly=iq.report_one(card,z['Z'][uu],y[use],marks[use],z['mix'][uu,a],ids[use],pai[use]);membership[use]=ss;jbf[use]=lj;ybf[use]=ly
                    self.data385[key].append((z['X'][sel],aa,y,marks,ids))
                    for nm,v in dict(actual=av,y=y,M=marks,ids=ids,scope=membership,log_joint=jbf,log_y=ybf,remaining=int(self.credit385[key])).items():end[t+ar+'_'+nm]=v
            else:
                ll=np.arange(len(ix0))
                for r,c in z['ops'].items():
                    both,y,_=pairout(ll,c);end[t+r+'_z']=both[:,0];end[t+r+'_y']=y;scores[k][r]=int(y.sum())
                    if blind:end[t+r+'_used_y']=y if self.use385[k,r] else np.zeros(len(y),int)
                if blind:
                    yz=np.empty((len(ix0),4),int)
                    for a in range(4):yz[:,a]=pairout(ll,np.where(z['nom']==a,-1,a))[0][:,0]
                    end[t+'measured_z']=yz
        dump(d/'terminal.npz',end)
        if train and (j+1)%cfg['epoch']==0:self.close_epoch(j+1-cfg['epoch'])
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
