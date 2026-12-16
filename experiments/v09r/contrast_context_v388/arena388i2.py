"""Intervene on an earlier legal request. Endpoint labels are unavailable until every experiment in the panel has been issued."""
from arena388 import Common,E,D3,D4,rd,read,save,dump,utc,B,K,Counter,public,prev,M,np,Timing,context,Model,features,CATS,iq,os,Path,json,gzip
from learner388 import Learner,key as domain_key
from channels388 import bank,side,yval
from factor_model import ExperimentChoice,design
C=read(E/'factor_contract.json')
def pub(te):return [[[int(v) for v in s.at.x],int(s.at.base),int(s.at.action)] for s in te.trace]
def hrow(tr):return bank([tr[0][0]+[tr[0][1]]],[tr[1][0]+[tr[1][1]]],[tr[0][2]])
def effects(route,root,u,q1,q2,a,goal,card):
    zz=[];paths=[];steps=0
    for q0 in (-1,u):
        b,bt,_=route[(root,q0,q1,q2,-1)];v,tr,_=route[(root,q0,q1,q2,a)];steps+=len(bt)+len(tr)
        assert bt[:3]==tr[:3] and ((len(bt)>3)==(len(tr)>3));assert len(bt)<=3 or bt[3][:2]==tr[3][:2]
        zz.append((b,v));paths.append(bt)
    a0,a1=paths;assert a0[0][:2]==a1[0][:2];reach=len(a1)>3 and len(a0)>3;h0=bool(side(hrow(a0),card)[0]);h1=bool(side(hrow(a1),card)[0]) if len(a1)>=2 else None
    y=[int(yval(np.array(p),np.array(v),np.array(goal))) for p,v in zz];flip=bool(reach and h1!=h0);dx=int(y[1]-y[0]);fav=int((1 if h1 else -1)*dx) if flip else None
    same_x=False
    if reach:
        xx=[features(np.array([goal]),np.array([z[2][0]+[z[2][1]]]),np.array([q2]),np.array([z[3][0]+[z[3][1]]]),np.array([z[2][2]])) for z in paths];same_x=bool(np.array_equal(*xx))
    return dict(raw=zz,y=y,early_changed=int(a0[0][2]!=a1[0][2]),reach=int(reach),side=[h0,h1],flip=int(flip),effect_changed=int(dx!=0),inform=int(flip and dx!=0),fav=fav,same_x=int(same_x),steps=steps)
class Factor(Common):
    def boot(self,parent):
        p=parent/str(self.i);ff=read(p/'frozen388.json');h3=D3/'run1'/str(self.i);h4=D4/'run1'/str(self.i)
        wf=rd(h3/'frozen383.npz');a3=read(h3/'adopt.json');old=read(h4/'frozen.json');a4=read(h4/'adopt.json');self.m={};self.active={};self.p4={};self.ac4={};self.md={};self.ask={}
        for k in K:
            t=k+'_';m=Timing(wf[t+'wn'].shape[0],self.cfg)
            for nm in m.snapshot():setattr(m,nm,wf[t+nm])
            self.m[k]=m;self.active[k]=a3[t+'timing'];self.p4[k]=Model.restore(old[t+'focus']);self.ac4[k]=a4[t+'focus'];self.md[k]=Learner.restore(ff[t+'contrast']);self.ask[k]=ExperimentChoice(self.cfg['ridge'])
    def factorial_route(self,root,commands):
        ep=B.p.Port(*self.native_args(root),when=-1,move=None);receipt=[]
        for time,action in enumerate(commands):
            if not ep.live:break
            _,nom=ep.public();submit=nom if action<0 else action;ep.when=time;ep.move=None if submit==nom else submit;ep.step();rc=ep.receipt
            assert rc['t']==time and rc['submitted']==submit and rc['executed']==ep.trace[-1].at.action
            receipt.append([int(nom),int(submit),int(rc['executed'])])
        te=ep.finish();return int(te.result),pub(te),receipt
    def block(self,ph,j):
        d=self.d/f'{j:03}_{ph}';d.mkdir();train=ph=='practice';blind=ph=='blind';cfg=self.cfg
        assert ph in ('practice','blind')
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
        experiments=[];opps={};natpre={};counts=Counter();rank=rng.random((n,4));earlyrank=rng.random((n,4));order_i=rng.random(n)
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
            possibles=[];opps[k]=[];m=self.md[k]
            for loc,l0 in enumerate(elig):
                l=int(l0);root=int(before['root'][l]);goal=int(g[l]);ep=pool3[trip[l]];tr=pub(ep);assert len(tr)==3;H=hrow(tr);o=tr[0][0]+[tr[0][1]];e0=tr[0][2];q1=int(P['a'][ix[l]]) if z['e'][l] else tr[1][1];q2=int(z['req'][l])
                options=[a for a in np.flatnonzero(allow[loc]) if domain_key(goal,a) in m.cards];mutable=[a for a in options if m.cards[domain_key(goal,a)]['f']>=13]
                opps[k].append([root,goal,allow[loc].astype(int).tolist(),list(map(int,options)),list(map(int,mutable))]);counts[k+'_sites']+=1;counts[k+'_any_card']+=int(bool(options));counts[k+'_candidate_mutable']+=int(bool(mutable))
                if not mutable:continue
                a=int(max(mutable,key=lambda act:rank[l,act]));rule=m.cards[domain_key(goal,a)];sb=bool(side(H,rule)[0]);x=design(o,e0,sb,rule,a,goal)
                nom0=o[9];rand=int(max((act for act in range(4) if act!=nom0),key=lambda act:earlyrank[l,act]));learn,v=(rand,None) if train else self.ask[k].offer(x,nom0,earlyrank[l])
                rec=dict(k=k,root=root,goal=goal,l=l,keep_prefix=tr,q1=q1,q2=q2,a=a,rule=rule,side=sb,x=x.tolist(),nom0=nom0,rand=rand,learn=int(learn),lot=float(order_i[l]),slotlot=rank[l].tolist(),earlylot=earlyrank[l].tolist(),scores=v.tolist() if v is not None else None)
                possibles.append(rec);natpre[root,q1,q2]=tr
            experiments+=sorted(possibles,key=lambda x:(x['lot'],x['l']))[:cfg['nq']]
        # Immutable before any counterfactual replays, including learner's nomination on the blind panels.
        save(d/'issued.json',dict(experiments=experiments,opportunities=opps,screened=len(P['ids']),upstream_sites=n,counts=counts))
        todo=set()
        for z in experiments:
            for q0 in {-1,z['learn'],z['rand']}:
                for q3 in (-1,z['a']):todo.add((z['root'],q0,z['q1'],z['q2'],q3))
        res={};steps=0
        with gzip.open(d/'factor_routes.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
            for ky in sorted(todo):
                v,tr,receipt=self.factorial_route(ky[0],ky[1:]);steps+=len(tr);res[ky]=(v,tr,receipt)
                if ky[1]==-1:assert tr[:3]==natpre[ky[0],ky[2],ky[3]]
                f.write(json.dumps([ky,v,tr,receipt],separators=(',',':'))+'\n')
        receipts=[]
        for z in experiments:
            row={}
            for arm in (('rand',) if train else ('rand','learn')):
                ee=effects(res,z['root'],z[arm],z['q1'],z['q2'],z['a'],z['goal'],z['rule']);assert ee['side'][0]==z['side'];row[arm]=ee
                if train:self.ask[z['k']].see(np.asarray(z['x']),z[arm],ee['flip'],ee['inform'])
            receipts.append(row)
        save(d/'actual.json',dict(receipts=receipts,physical_replay_routes=len(res),physical_replay_steps=steps));self.free(P)
        return dict(screened=len(P['ids']),route_steps=steps,routes=len(res),questions=len(experiments))
