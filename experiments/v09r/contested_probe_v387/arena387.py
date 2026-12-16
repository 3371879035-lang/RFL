"""A paid pair of alternatives is issued before any comparison outcome exists."""
from pathlib import Path
import sys,json,os,gzip
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[v]='1'
E=Path(__file__).resolve().parent;D6=E.parent/'action_reversal_v386';D5=E.parent/'counterexample_inquiry_v385';sys.path[:0]=[str(D6),str(D5)]
from arena385_fixed import Common,D4,D3,rd,read,save,dump,utc,B,K,Counter,public,prev,M,np,Timing,context,value,Model,features,CATS,iq
from crossover386 import read_data
from learner387 import Learner,pick,select,cat,PAIRS
C=read(E/'contract.json');AR=tuple(C['arms']);ROLES=tuple(C['roles'])
def starting(lib,Z,allow,mix,mass):
    ops={};es=[]
    for r in ('relative','crossover','retained385'):
        c,y,cov=iq.act(lib[r],Z,allow,mix,mass);ops[r]=c
        if r!='retained385':es.append(np.where((cov>0)&allow,y,mix@CATS))
    return np.stack(es,2),ops
class Study(Common):
    def boot(self):
        h3=D3/'run1'/str(self.i);h4=D4/'run1'/str(self.i);h5=D5/'run2'/str(self.i);h6=D6/'run1'/str(self.i)
        wf=rd(h3/'frozen383.npz');ac=read(h3/'adopt.json');p4=read(h4/'frozen.json');ac4=read(h4/'adopt.json');f6=read(h6/'frozen386.json')
        self.m={};self.active={};self.p4={};self.ac4={};self.ref={};self.models387={};self.credit387=Counter();self.use387={};arch={}
        for k in K:
            t=k+'_';m=Timing(wf[t+'wn'].shape[0],self.cfg)
            for nm in m.snapshot():setattr(m,nm,wf[t+nm])
            self.m[k]=m;self.active[k]=ac[t+'timing'];self.p4[k]=Model.restore(p4[t+'focus']);self.ac4[k]=ac4[t+'focus']
            self.ref[k]={r:f6[t+r] for r in ('relative','crossover','retained385')}
            _,rows,pri=read_data(h5,k,109);X,A,Y,MK,ids=cat(rows);hist=(X,A,Y,MK,ids,Y-np.concatenate(pri)@CATS)
            for n,v in zip(('X','A','Y','M','root','res'),hist):arch[t+n]=v
            for ar in AR:self.models387[k,ar]=Learner(hist,self.cfg)
        dump(self.d/'initial_memory.npz',arch);self.freeze('initial')
    def freeze(self,stamp='frozen'):
        dump(self.d/(stamp+'387.npz'),{k+'_'+ar+'_'+s:v for (k,ar),m in self.models387.items() for s,v in m.pack().items()})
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
        pair_ties=rng.random((n,len(PAIRS)));draw=rng.standard_normal((n,2,4,cfg['mc']));late['pair_ties']=pair_ties;late['draw']=draw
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
            base,ops=starting(self.ref[k],Z,allow,mix,cfg['prior_mass']);z.update(base=base,preds={},sel={});late[t+'base_heads']=base
            for r in ('relative','crossover','retained385'):late[t+'old_'+r]=ops[r]
            for ar in AR:
                m=self.models387[k,ar];p=m.predict(X,base,allow,draw[elig] if train else None);z['preds'][ar]=p
                for nm in ('mu','sd','gate','choice','votes','pm','state'):late[t+ar+'_'+nm]=p[nm]
                late[t+ar+'_marker']=m.marker.copy()
                if train:
                    self.credit387[k,ar]+=cfg['deposit'];budget=int(self.credit387[k,ar]);sel,aa,reason,priority=select(ar,allow,p['votes'],p['probs'],lot[elig],pair_ties[elig],budget//cfg['max_route'])
                    z['sel'][ar]=sel,aa,reason;late[t+ar+'_probs']=p['probs']
                    for nm,v in dict(sel=sel,aa=aa,reason=reason,priority=priority,credit=budget).items():late[t+ar+'_'+nm]=v
                    for sl,ab in zip(sel,aa):keys.update((*trip[elig[sl]],int(v)) for v in ab if v>=0)
            if not train:
                pt=z['preds']['inquire'];cmds={ar:z['preds'][ar]['choice'] for ar in AR}
                cmds.update(direct=pt['votes'][:,0],mediated=pt['votes'][:,1],fixed_mix=pick(pt['mu'].mean(1),allow),before_practice=pick(base.mean(2),allow),relative386=ops['relative'],narrow386=ops['crossover'],current=ops['retained385'])
                z['ops']=cmds
                for r,c in cmds.items():
                    late[t+r+'_candidate']=c;keys.update((*trip[elig[l]],int(v)) for l,v in enumerate(c) if v>=0)
                    if blind:late[t+r+'_retained']=c if self.use387[k,r] else cmds['current']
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
                for ar,(sel,aa,reason) in z['sel'].items():
                    tag=t+ar+'_';p=z['preds'][ar];m=self.models387[k,ar];yy=np.empty(aa.shape,int);zz=yy.copy();steps=yy.copy();markers=np.zeros((*aa.shape,len(iq.MN)),bool)
                    for hcol in (0,1):
                        ab,y,res=pairout(sel,aa[:,hcol]);yy[:,hcol]=y;zz[:,hcol]=ab[:,0];steps[:,hcol]=np.where(aa[:,hcol]>=0,ab[:,1],0)
                        for rr,(sl,v,rec) in enumerate(zip(sel,aa[:,hcol],res)):
                            if v>=0:markers[rr,hcol]=iq.markers(out[(*trips[ix0[sl]],-1)][2],rec[2])
                    self.credit387[k,ar]-=int(steps.sum());assert self.credit387[k,ar]>=0
                    roots=before['root'][ix0];pred,delta=m.record(z['X'],z['base'],p,sel,aa,yy,markers,roots);m.refresh((j+1)%cfg['epoch']==0)
                    for nm,v in dict(y=yy,z=zz,steps=steps,M=markers,root=roots[sel],pre_delta=pred,observed_delta=delta,remaining=self.credit387[k,ar]).items():end[tag+nm]=v
            else:
                ll=np.arange(len(ix0));yy={}
                for r,c in z['ops'].items():
                    both,y,_=pairout(ll,c);yy[r]=y;end[t+r+'_z']=both[:,0];end[t+r+'_y']=y;scores[k][r]=int(y.sum())
                if blind:
                    for r in ROLES:end[t+r+'_used_y']=yy[r] if self.use387[k,r] else yy['current']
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
