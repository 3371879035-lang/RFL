from pathlib import Path
import os,sys,json,gzip
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[v]='1'
E=Path(__file__).resolve().parent;P1=E.parent/'prospective_sequence_v381';sys.path.insert(0,str(P1))
from arena381 import Study as Old381,old,P8,prev,B,M,rd,read,dump,save,utc,K,public,Counter
from policy381 import TemporalPolicy
from question382 import *
C=read(E/'contract.json')
class Study(old.Study):
    branch=Old381.branch
    def __init__(self,i,cfg,r):
        super().__init__(i,cfg,r);p=P8/'run1'/str(i);self.th=rd(p/'frozen.npz');self.ok8=read(p/'adopt.json');q=P1/'run1'/str(i)
        self.policy={k:TemporalPolicy(q,k,'rfl') for k in K};self.books={k:Book() for k in K};self.learn382={k:Ask(prev.CORE+1+4+4+6,cfg) for k in K};self.balance=dict.fromkeys(K,0);self.ap={}
        for w in range(read(P1/'run1'/'train_end.json')['waves']['practice']):
            d=q/f'{w:03}_practice';b=rd(d/'before.npz');e=rd(d/'early_commit.npz');z=rd(d/'observed.npz');sel=e['sel'];g=b['goal'][sel]
            for k in K:
                t=k+'_';zp=z[t+'parent_z_steps'][sel,0];a=z[t+'rfl_pair'];self.books[k].put(keys(e[t+'core'][sel],g),np.c_[signed(zp,a[:,0,0],g),signed(zp,a[:,1,0],g)])
        self.freeze('initial')
    def freeze(self,name):
        out={}
        for k in K:
            t=k+'_';book=self.books[k].tab;m=self.learn382[k]
            for key in ('W','Wplus','delta','WG','prev','freq'):out[t+key]=getattr(m,key)
            out[t+'book_keys']=np.asarray([np.frombuffer(z,np.float32) for z in book],dtype='f').reshape(-1,prev.CORE+1);out[t+'book_counts']=np.asarray(list(book.values())).reshape(-1,8)
            out[t+'signal_keys']=np.asarray([np.frombuffer(z,np.float32) for z in m.local],dtype='f').reshape(-1,prev.CORE+1);out[t+'signal_counts']=np.asarray(list(m.local.values())).reshape(-1,5);out[t+'credit']=self.balance[k]
        dump(self.d/(name+'.npz'),out)
    def block(self,ph,w):
        cfg=self.cfg;tr=ph=='practice';blind=ph=='blind';d=self.d/f'{w:03}_{ph}';d.mkdir()
        with open(os.devnull,'w') as log:self.f=log;P=self.frame(ph,w);h=self.early_inputs(P,w,ph,d)
        ix=h['ix'];n=len(ix);ii=np.arange(n);g=h['goal'];rng=h['rng'];pub=public(P,ix);h1=prev.frame(pub['arr']);before=rd(d/'before.npz')
        order=rng.permutation(n);rand=rng.random(n);coin=rng.random(n);un=rng.random(n);fake_u=rng.random(n);extorder=rng.permutation(n)
        union=np.zeros(n,bool);data={};st=dict(order=order,random=rand,coin=coin,un=un,fake_u=fake_u,extra_order=extorder,inherited_paid=h['notice']);post={};go={};readmask={};need={};facts={};physical=Counter(opened=len(P['ids']),eligible=n,inherited_reads=h['reads'])
        for k in K:
            t=k+'_';xx=h['x'][k];e=(h['b'][k]^(M.score(xx,h['p'][k],self.early[k])>0)).astype(int);hc=np.array([self.bk[k].get(prev.sig(v,gg,of),np.zeros(3,int)) for v,gg,of in zip(xx,g,pub['offer'])])
            core=np.c_[xx,e,np.eye(4)[pub['offer']],h1,(hc[:,0]>0)&(hc[:,2]>0),np.log1p(hc.sum(1))]
            pp=self.policy[k].begin(core,g);anchor=pp['command'];kk=keys(core,g);hist=self.books[k].read(kk);x,base=design(core,g,pp['conditional_p'],pp['parent_p'],hist)
            model=self.learn382[k];s=model.predict(x,base,hist,kk,g,fake_u);ids=ii[~before[t+'loc_q']];elig=np.zeros(n,bool);elig[ids]=True
            ag,rg=queries(n,ids,order,rand,s['value'],cfg['price'],cfg['slate'])
            if tr:
                sel,wt,shadow=allocation(ids,order,s['priority'],s['previous_priority'],coin,un,cfg['tickets'],w<cfg['warm_waves']);reserve=(self.balance[k]+len(sel))//cfg['step_reserve'];ex=extorder[elig[extorder]&~np.isin(extorder,sel)][:reserve]
                wanted=np.zeros(n,bool);wanted[sel]=True
            else:
                sel=np.array([],int);wt=np.array([],float);shadow=ex=np.array([],int);wanted=ag|rg
            union|=wanted;data[k]=dict(x=x,b=base,core=core,e=e,kk=kk,hist=hist,seal=s,anchor=anchor,ids=ids,sel=sel,wt=wt,shadow=shadow,ex=ex,wanted=wanted,ag=ag,rg=rg,elig=elig,plan=pp)
            for field,v in dict(core=core,anchor=anchor,early=e,history=hist,base=base,parent_p=pp['parent_p'],conditional_p=pp['conditional_p'],ids=ids,sel=sel,weight=wt,shadow=shadow,extra=ex,credit_before=self.balance[k],ask=ag,random_ask=rg,op_read=wanted,**s).items():st[t+field]=v
        dump(d/'before_new_read.npz',st)
        # A shared physical query may satisfy more than one authorized user, never reveal its value to the others.
        paid=h['notice'].copy();new=union&(paid<0);paid[new]=self.notice(P,ix,new)[new];physical['new_operator_reads']=int(new.sum());post['new_physical']=new
        for k in K:
            t=k+'_';di=data[k];s=di['seal'];eligible=di['elig'];wanted=di['wanted'];anchor=di['anchor'];obs=np.where(wanted,paid,-1);sidx=np.maximum(0,obs-3);assert np.all((obs[wanted]>=3)&(obs[wanted]<=7))
            acts={};masks={};ne=np.zeros((n,3),bool);ne[:,0]=True;ne[ii,anchor]=True
            if tr:
                ne[di['sel']]=True;ne[di['ex']]=True
            else:
                for a in ROLES:
                    q=di['ag'] if a=='active' else di['rg'] if a=='random' else np.zeros(n,bool)
                    choice={'practice':s['plain'],'more':s['more'],'never':s['c0'],'free':s['free']}.get(a,s['free'])
                    current=np.where(eligible,choice,anchor).copy();current[q]=s['cs'][ii[q],sidx[q]];masks[a]=q;acts[a]=current;ne[ii,current]=True
                    post[t+a+'_cmd']=current;post[t+a+'_query']=q
                    if blind:
                        keep=self.ap[k,a];post[t+a+'_used']=current if keep else anchor;post[t+a+'_used_query']=q if keep else np.zeros(n,bool)
                if blind:ne[eligible]=True
            post[t+'notice']=obs;post[t+'required_programs']=ne;need[k]=ne;go[k]=acts;readmask[k]=masks
        dump(d/'issued_before_successor.npz',post)
        # Measurement-only notices are acquired after all operating early commands were sealed.
        if blind:
            remaining=np.logical_or.reduce([di['elig'] for di in data.values()])&(paid<0);paid[remaining]=self.notice(P,ix,remaining)[remaining];physical['new_audit_reads']=int(remaining.sum());dump(d/'measurement_notice.npz',dict(mask=remaining,notice=paid))
        epool={};pub2={};commands={};branch={};plans={}
        def reached(l,e):
            key=int(l),int(e)
            if key not in pub2:
                ep=self.reach(P,ix[l],int(e));p=ep.public();epool[key]=ep;pub2[key]=[*p[0],p[1]]
            return pub2[key]
        def issue(k,l,f,a):commands.setdefault((int(l),int(data[k]['e'][l])^f),set()).add(int(a))
        for k in K:
            t=k+'_';di=data[k];core=di['core'];es=di['e'];ne=need[k];plan0=di['plan']
            for f in (0,1):
                li=ii if not f else ii[ne[:,2]];pre=t+str(f)+'_';plans[pre+'ids']=li;natall=np.full(n,-1,int);respall=natall.copy();branch[k,f]=natall,respall
                if not len(li):continue
                ob=np.asarray([reached(l,int(es[l])^f) for l in li],int);nat,local=self.branch(k,core[li],g[li],f,ob);natall[li]=nat
                pl=dict(x=plan0['x'][li],goal=g[li],command=np.full(len(li),f+1,int));resp=self.policy[k].respond(pl,ob,nat,local);respall[li]=resp
                for nm,v in dict(obs=ob,natural=nat,response=resp,local=local).items():plans[pre+nm]=v
                if not f:
                    for l,a in zip(li,nat):issue(k,l,0,a)
                for l in li[ne[li,f+1]]:issue(k,l,f,respall[l])
        dump(d/'reached_issued.npz',plans);endmap={}
        with gzip.open(d/'routes.jsonl.gz','xt',compresslevel=1,encoding='utf8') as f0:
            for key,ms in sorted(commands.items()):
                l,e=key
                for a in sorted(ms):
                    ep=epool.pop(key) if key in epool else self.reach(P,ix[l],e);p=ep.public();assert [*p[0],p[1]]==pub2[key];ep.when=2;ep.move=a-1 if a else None;out=ep.finish()
                    trj=[[[int(j) for j in v[0]],int(v[1]),int(v[2])] for v in B.p.compact(out)];assert trj[1][0]+[trj[1][1]]==pub['arr'][l].tolist() and trj[2][0]+[trj[2][1]]==pub2[key] and len(trj)<=14
                    z=int(out.result);endmap[l,e,a]=z,len(trj);physical.update(routes=1,route_steps=len(trj));f0.write(json.dumps([l,e,a,z,trj],separators=(',',':'))+'\n')
        assert not epool;raw={};scores={}
        for k in K:
            t=k+'_';di=data[k];ne=need[k];es=di['e'];zz=np.full((n,3),-1,int);steps=zz.copy()
            for l,c in zip(*np.where(ne)):
                f=int(c==2);a=branch[k,f][int(c!=0)][l];zz[l,c],steps[l,c]=endmap[int(l),int(es[l])^f,int(a)]
            zp=zz[:,0];yy=np.where(ne,signed(zp[:,None],zz,g[:,None]),-9);old=di['anchor'];raw[t+'z']=zz;raw[t+'steps']=steps;raw[t+'y']=yy
            if tr:
                sel=di['sel'];ex=di['ex'];wt=di['wt'];stepbill=int(steps[ex,1:].sum());self.balance[k]+=len(sel)-stepbill;assert self.balance[k]>=0
                y=yy[sel,1:];real,imag=self.learn382[k].update(di['x'],di['b'],di['hist'],di['kk'],sel,post[t+'notice'][sel]-3,y,wt,ex,yy[ex,1:],di['seal'])
                self.books[k].put([di['kk'][l] for l in sel],y);raw[t+'test_real']=real;raw[t+'test_imag']=imag;raw[t+'credit_after']=self.balance[k];raw[t+'practice_extra_steps']=stepbill
            else:
                scores[k]={}
                for a in ROLES:
                    delta=yy[ii,go[k][a]]-yy[ii,old];scores[k][a]=int(40*delta.sum()-readmask[k][a].sum())
        dump(d/'observed.npz',raw)
        ff=P['f'];at={int(o):j for j,o in enumerate(ff['at'])};elig=set(ix);tail=[];over=0
        for pos,root in enumerate(P['ids']):
            j=at.get(pos)
            if j in elig:continue
            if j is None:
                tm=ff['ts'][pos];key=None if tm<0 else B.path_key(tm,ff['s0'][pos] if tm==0 else ff['s1'][pos])
            else:key=(1,int(P['a'][j])) if P['orig'][j] else None
            ep=ff['ep'][pos] if key is None else B.p.Port(*self.native_args(root),when=key[0],move=key[1]);out=ep.finish();tail.append([root,int(out.result),len(B.p.compact(out))]);over+=int(key is not None)
        rt=np.asarray(tail,int).reshape(-1,3);dump(d/'tail.npz',dict(root_z_steps=rt));physical.update(tail_steps=int(rt[:,2].sum()),overhead=n+over,steps=physical['route_steps']+int(rt[:,2].sum())+n+over)
        self.free(P);save(d/'done.json',dict(physical=physical,scores=scores));return physical,scores
