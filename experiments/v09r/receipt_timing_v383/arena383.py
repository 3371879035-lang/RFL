from pathlib import Path
import sys,os,json,gzip
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[v]='1'
E=Path(__file__).resolve().parent;D=E.parent/'paid_question_v382';sys.path.insert(0,str(D))
from arena382 import Old381,old,P8,prev,B,M,rd,read,dump,save,utc,K,public,Counter
from policy382 import FeedbackInquiry
from learn383 import *
CFG=read(E/'contract.json')
class Study(old.Study):
    branch=Old381.branch
    def __init__(self,i,cfg,r):
        super().__init__(i,cfg,r);p=P8/'run1'/str(i);self.th=rd(p/'frozen.npz');self.ok8=read(p/'adopt.json')
        self.policy={k:FeedbackInquiry(D/'run1',i,k,'active') for k in K};self.models={};self.adopt={}
    def freeze(self):
        dump(self.d/'frozen383.npz',{k+'_'+a:v for k,m in self.models.items() for a,v in m.snapshot().items()})
    def block(self,ph,j):
        d=self.d/f'{j:03}_{ph}';d.mkdir();cfg=self.cfg;tr=ph=='practice';held=ph=='blind'
        with open(os.devnull,'w') as log:self.f=log;P=self.frame(ph,j);h=self.early_inputs(P,j,ph,d)
        ix=h['ix'];n=len(ix);ii=np.arange(n);pub1=public(P,ix);g=h['goal'];rng=h['rng'];pold=h['notice'];before=rd(d/'before.npz');h1=prev.frame(pub1['arr'])
        order=rng.permutation(n);rand=rng.random(n);fake_u=rng.random(n);sel=np.sort(rng.choice(n,min(cfg['tickets'],n),replace=False)) if tr else np.array([],int)
        b0=dict(order=order,rand=rand,fake_u=fake_u,sel=sel);st={};PEND={};need=np.zeros(n,bool)
        for k in K:
            t=k+'_';xx=h['x'][k];e=(h['b'][k]^(M.score(xx,h['p'][k],self.early[k])>0)).astype(int);hc=np.array([self.bk[k].get(prev.sig(v,gg,of),np.zeros(3,int)) for v,gg,of in zip(xx,g,pub1['offer'])]);core=np.c_[xx,e,np.eye(4)[pub1['offer']],h1,(hc[:,0]>0)&(hc[:,2]>0),np.log1p(hc.sum(1))]
            pen=self.policy[k].propose(core,g,before[t+'loc_q'],order,rand,fake_u);need|=pen.ask;PEND[k]=pen;st[k]=dict(core=core,e=e);b0[t+'core']=core;b0[t+'request']=pen.ask
        dump(d/'before_read.npz',b0);paid=pold.copy();new=need&(paid<0);paid[new]=self.notice(P,ix,new)[new]
        t1={};pc=Counter(opened=len(P['ids']),eligible=n,inherited_reads=h['reads'],v382_new_reads=int(new.sum()))
        for k in K:
            t=k+'_';pen=PEND[k];plan=self.policy[k].commit(pen,paid[pen.ask]);st[k].update(plan=plan,cmd=plan['command'],e1=plan['early_offer']);t1[t+'cmd']=plan['command'];t1[t+'early']=plan['early_offer'];t1[t+'paid']=np.where(pen.ask,paid,-1)
        dump(d/'t1_issued.npz',t1)
        pool2={};seen2={};pre3={};pool3={}
        def get2(l,e):
            key=int(l),int(e)
            if key not in seen2:
                ep=self.reach(P,ix[l],int(e));v=ep.public();seen2[key]=[*v[0],v[1]];pool2[key]=ep
            return seen2[key]
        def instance2(l,e):
            get2(l,e);key=int(l),int(e)
            return pool2.pop(key) if key in pool2 else self.reach(P,ix[l],int(e))
        def start3(l,e,u):
            ep=instance2(l,e);nom=seen2[int(l),int(e)][9];ep.when=2;ep.move=None if int(u)==nom else int(u);ep.step()
            rec=ep.receipt;assert rec['t']==2 and rec['submitted']==int(u) and ep.trace[-1].at.action==rec['executed']
            if ep.live:
                vv=ep.public();row=[*vv[0],vv[1]]
            else:row=[-1]*10
            return ep,(row,int(rec['executed']),bool(ep.live))
        def observed3(l,e,u):
            key=int(l),int(e),int(u)
            if key not in pre3:pool3[key],pre3[key]=start3(*key)
            return pre3[key]
        issued={}
        for k in K:
            t=k+'_';di=st[k];c=di['cmd'];e=di['e1'];core=di['core'];ob=np.array([get2(l,u) for l,u in enumerate(e)]);nom=ob[:,9];nat=np.full(n,-1,int);local=np.zeros((n,5,3));pl=di['plan']
            for f in (0,1):
                ls=ii[(c==2)==bool(f)]
                if len(ls):nat[ls],local[ls]=self.branch(k,core[ls],g[ls],f,ob[ls])
            resp=self.policy[k].respond(pl,ob,nat,local);base=np.where(resp==0,nom,resp-1);x=context(core,g,e,c,base,ob,local)
            if k not in self.models:self.models[k]=Timing(x.shape[1],cfg)
            b=self.models[k].begin(x,base);di.update(ob=ob,nat=nat,local=local,base=base,x=x,b=b)
            for field,a in dict(x=x,ob=ob,natural=nat,local=local,base_submit=base,**b).items():issued[t+field]=a
        dump(d/'t2_before_execution.npz',issued)
        late={};needkeys=set()
        for k in K:
            t=k+'_';di=st[k];e=di['e1'];base=di['base'];b=di['b'];x=di['x']
            rr=[observed3(l,ee,u) for l,(ee,u) in enumerate(zip(e,base))];ob3=np.asarray([a for a,_,_ in rr]);act=np.asarray([a for _,a,_ in rr]);alive=np.asarray([a for _,_,a in rr],bool)
            q=self.models[k].arrived(x,b,ob3,alive,act);cmds=commands(b,q);di.update(q=q,act=act,alive=alive,ob3=ob3,cmds=cmds)
            ne=np.zeros((n,9),bool);ne[:,0]=True
            for a,cmd in cmds.items():ne[ii,cmd]=True;late[t+a+'_cmd']=cmd
            if tr:ne[sel]=True
            if held:ne[:]=True
            def logical(l,a):
                e0=int(e[l]);u=int(base[l]);v=-1
                if 1<=a<=4:u=int(a-1)
                elif a>=5 and alive[l] and a-5!=ob3[l,9]:v=int(a-5)
                return int(l),e0,u,v
            paths={(int(l),int(a)):logical(l,a) for l,a in zip(*np.where(ne))};needkeys.update(paths.values());di.update(paths=paths,ne=ne)
            for field,v in dict(reached=ob3,live=alive,actual_receipt=act,required=ne,**q).items():late[t+field]=v
            if held:
                for a,cmd in cmds.items():late[t+a+'_retained']=cmd if self.adopt[k,a] else np.zeros(n,int)
        dump(d/'t3_after_receipt.npz',late)
        # Operations fully sealed. Only now may held measurement open other early branches of the OLD menu.
        if held:
            oldpack={}
            for k in K:
                t=k+'_';di=st[k];oldpaths=np.empty((n,3,2),int)
                for f in (0,1):
                    ea=di['e']^f;ob=np.array([get2(l,u) for l,u in enumerate(ea)]);nat,local=self.branch(k,di['core'],g,f,ob);pl=dict(x=di['plan']['x'],goal=g,command=np.full(n,f+1,int));r=self.policy[k].respond(pl,ob,nat,local)
                    for c,how in ([(0,nat),(1,r)] if not f else [(2,r)]):
                        su=np.where(how==0,ob[:,9],how-1);oldpaths[:,c]=np.c_[ea,su]
                        needkeys.update((l,int(ea[l]),int(su[l]),-1) for l in range(n))
                di['oldpaths']=oldpaths;oldpack[t+'paths']=oldpaths
            dump(d/'measurement_only_oldmenu.npz',oldpack)
        en={}
        with gzip.open(d/'routes.jsonl.gz','xt',encoding='utf8',compresslevel=1) as fp:
            for key in sorted(needkeys):
                l,e,u,v=key;key3=(l,e,u)
                if key3 in pool3:ep=pool3.pop(key3)
                else:ep,obs=start3(l,e,u)
                if v>=0:assert ep.live and ep.public()[1]!=v;ep.when=3;ep.move=v
                out=ep.finish();z=int(out.result);path=[[[int(h) for h in y[0]],int(y[1]),int(y[2])] for y in B.p.compact(out)]
                assert len(path)<=14 and path[1][0]+[path[1][1]]==pub1['arr'][l].tolist() and path[2][0]+[path[2][1]]==seen2[l,e]
                en[key]=z,len(path);pc.update(routes=1,route_steps=len(path));fp.write(json.dumps([*key,z,path],separators=(',',':'))+'\n')
        assert not pool2 and not pool3;terminal={};scores={}
        for k in K:
            t=k+'_';di=st[k];ne=di['ne'];raw=np.full((n,9),-1,int);steps=raw.copy()
            for (l,a),key in di['paths'].items():raw[l,a],steps[l,a]=en[key]
            y=np.where(ne,value(raw[:,0,None],raw,g[:,None]),-9);terminal[t+'z']=raw;terminal[t+'steps']=steps;terminal[t+'y']=y
            if tr:
                util=self.models[k].add(di['x'],di['b'],di['q'],di['act'],sel,y[sel,1:5],y[sel,5:9]);terminal[t+'prospective_option_test']=util
            if not tr:scores[k]={a:int(y[ii,cmd].sum()) for a,cmd in di['cmds'].items()}
            if held:
                oldz=np.array([[en[l,int(e),int(u),-1][0] for e,u in rr] for l,rr in enumerate(di['oldpaths'])]);assert np.array_equal(oldz[ii,di['cmd']],raw[:,0]);terminal[t+'old_z']=oldz
        dump(d/'terminal.npz',terminal)
        ff=P['f'];at={int(p):jj for jj,p in enumerate(ff['at'])};elig=set(ix);tail=[];over=0
        for pos,r in enumerate(P['ids']):
            h0=at.get(pos);ep0=ff['ep'][pos]
            if h0 in elig:over+=len(ep0.trace);continue
            if h0 is None:
                tm=ff['ts'][pos];key=None if tm<0 else B.path_key(tm,ff['s0'][pos] if tm==0 else ff['s1'][pos])
            else:key=(1,int(P['a'][h0])) if P['orig'][h0] else None
            if key is not None:over+=len(ep0.trace);ep0=B.p.Port(*self.native_args(r),when=key[0],move=key[1])
            out=ep0.finish();tail.append([r,int(out.result),len(out.trace)])
        tail=np.array(tail,int).reshape(-1,3);dump(d/'tail.npz',dict(root_z_steps=tail));pc.update(tail_steps=int(tail[:,2].sum()),discarded_prefix_steps=over,steps=pc['route_steps']+int(tail[:,2].sum())+over)
        self.free(P);save(d/'done.json',dict(physical=pc,scores=scores));return pc,scores
