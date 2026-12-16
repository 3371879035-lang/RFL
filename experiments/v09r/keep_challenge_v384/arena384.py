from pathlib import Path
import sys,os,json,gzip
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[v]='1'
E=Path(__file__).resolve().parent;D3=E.parent/'receipt_timing_v383';sys.path.insert(0,str(D3))
from arena383 import Study as Common,rd,read,save,dump,utc,B,K,Counter,public,prev,M,np
from learn383 import Timing,context,value
from learn384 import Model,Cases,features,propose,allocate,NAMES
C=read(E/'contract.json');AR=('uniform','focus');ROLES=tuple(C['roles'])
def sample(m,ad,x,base,obs3,act,live):
    b=m.begin(x,base);w=b['when'] if ad else np.zeros(len(x),int);imm=(w==1)&(b['now']!=0)
    late=np.full(len(x),-1,int);idx=np.flatnonzero(w==2)
    if len(idx):
        sub={k:v[idx] for k,v in b.items()};late[idx]=m.arrived(x[idx],sub,obs3[idx],live[idx],act[idx])['receipt']-1
    return w,imm,late
class Study(Common):
    def boot(self,src):
        self.src=src;h=src/str(self.i);wf=rd(h/'frozen383.npz');ac=read(h/'adopt.json')
        self.m={};self.active={};self.learn={};self.history={};self.db={};self.credit=Counter();self.kept384={}
        nw=read(src/'train_end.json')['waves'];init={}
        for k in K:
            t=k+'_';m=Timing(wf[t+'wn'].shape[0],self.cfg)
            for nm in m.snapshot():setattr(m,nm,wf[t+nm])
            self.m[k]=m;self.active[k]=ac[t+'timing'];db=Cases();ids=[];rng=np.random.default_rng(384013+137*self.i)
            for j in range(nw):
                p=h/f'{j:03}_practice';sel=rd(p/'before_read.npz')['sel']
                with np.load(p/'before.npz') as raw,np.load(p/'t2_before_execution.npz') as b,np.load(p/'t3_after_receipt.npz') as q,np.load(p/'terminal.npz') as z:
                    obs=b[t+'ob'][sel];req=b[t+'base_submit'][sel];obs3=q[t+'reached'][sel];act=q[t+'actual_receipt'][sel];live=q[t+'live'][sel];x=b[t+'x'][sel]
                    _,imm,late=sample(m,self.active[k],x,req,obs3,act,live)
                    good=live&~imm&(late<0);li,aa=np.where(good[:,None]&(np.arange(4)!=obs3[:,9,None]));fold=rng.integers(5,size=len(sel))
                    X=features(raw['goal'][sel],obs,req,obs3,act);Y=z[t+'y'][sel,5:9][li,aa]
                    db.add(X[li],aa,Y,fold[li]);ids.append(raw['root'][sel][li])
            data=db.arrays();init.update({t+n:v for n,v in zip(('x','a','y','fold'),data)});init[t+'root']=np.concatenate(ids)
            self.history[k]=Model().fit(db,True);snap=self.history[k].pack()
            for a in AR:self.db[k,a]=Cases(data);self.learn[k,a]=Model.restore(snap)
        dump(self.d/'initial_evidence.npz',init);save(self.d/'initial_models.json',{k:m.pack() for k,m in self.history.items()})
    def freeze(self):save(self.d/'frozen.json',{k+'_'+r:self.learn[k,r].pack() for k in K for r in AR})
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
            z.update(elig=elig,X=X,trip=trip,base3=v0,nom=nom,ops={},sel={})
            for nm,v in dict(ob3=ob,act=act,live=live,base3=v0,elig=elig,features=X).items():late[t+nm]=v
            keys.update((*ky,int(v)) for ky,v in zip(trip,v0))
            md={'history':self.history[k],**{ar:self.learn[k,ar] for ar in AR}}
            for r,model in md.items():
                pred=model.predict(X,nom)
                c=pred['choose'];z['ops'][r]=c;late[t+r+'_candidate']=c
                if r=='focus':
                    for v,a0 in [('pre','focus_pre'),('post','focus_post')]:z['ops'][a0]=pred[v+'_choice'];late[t+a0+'_candidate']=pred[v+'_choice']
                if r in AR and train:
                    alt,J=propose(pred,tie[elig]);key=k,r;self.credit[key]+=cfg['deposit'];budget=int(self.credit[key]);sel=allocate(J,lot[elig],min(len(elig),budget//cfg['max_route']),r=='focus')
                    z['sel'][r]=(sel,alt);basepred=pred['mix'][np.arange(len(X)),alt]
                    for nm,v in dict(sel=sel,alt=alt,J=J,credit=budget,p=basepred,weight=pred['weight'][np.arange(len(X)),alt],exp_pre=pred['pre'][np.arange(len(X)),alt],exp_post=pred['post'][np.arange(len(X)),alt]).items():late[t+r+'_'+nm]=v
                    keys.update((*trip[elig[l]],int(alt[l])) for l in sel)
                if not train:
                    for nm in ('pre','post','mix','weight','leaf','j'):late[t+r+'_'+nm]=pred[nm]
            if not train:
                for r,arr in z['ops'].items():
                    keys.update((*trip[elig[l]],int(v)) for l,v in enumerate(arr) if v>=0)
                    if blind:late[t+r+'_retained']=arr if self.kept384[k,r] else np.full(len(arr),-1,int)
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
                assert len(path)<=cfg['max_route'];out[key]=(z,len(path));fs.write(json.dumps([*key,z,path],separators=(',',':'))+'\n');bill.update(routes=1,route_steps=len(path))
        assert not pool3 and not pool
        scores={};end={}
        for k in K:
            t=k+'_';z=di[k];ix0=z['elig'];gg=g[ix0];trips=z['trip'];Y0=np.array([out[(*ky,int(v))][0] for ky,v in zip(trips,z['base3'])]);end[t+'base_z']=Y0;scores[k]={}
            def pair(rows,aa):
                l0=ix0[rows];a=np.array([out[(*trips[l],int(v))] for l,v in zip(l0,aa)],int).reshape(-1,2)
                return a,value(Y0[l0],a[:,0],gg[rows])
            if train:
                for r,(sel,a) in z['sel'].items():
                    av=a[sel];both,y=pair(sel,av);sp=int(both[:,1].sum());self.credit[k,r]-=sp;assert self.credit[k,r]>=0
                    self.db[k,r].add(z['X'][sel],av,y,fold[ix0[sel]])
                    self.learn[k,r].fit(self.db[k,r],(j+1)%cfg['refind']==0)
                    for nm,v in dict(actual=both,y=y,remaining=int(self.credit[k,r])).items():end[t+r+'_'+nm]=v
            else:
                ll=np.arange(len(ix0))
                for r,c in z['ops'].items():
                    both,y=pair(ll,c);end[t+r+'_z']=both[:,0];end[t+r+'_y']=y;scores[k][r]=int(y.sum())
                    if blind:end[t+r+'_used_y']=y if self.kept384[k,r] else np.zeros(len(y),int)
                if blind:
                    yz=np.empty((len(ix0),4),int)
                    for a in range(4):yz[:,a]=pair(ll,np.where(z['nom']==a,-1,a))[0][:,0]
                    end[t+'measured_z']=yz
        dump(d/'terminal.npz',end)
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
