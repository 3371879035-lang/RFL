from pathlib import Path
import os,sys,json,gzip
for vv in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[vv]='1'
E=Path(__file__).resolve().parent;P0=E.parent/'temporal_inquiry_v380';sys.path.insert(0,str(P0))
from run380_wirefix import old,P8,prev,np,B,M,rd,read,save,dump,utc,K,public,Counter,m
from learn381 import *
C=read(E/'contract.json')
def rows(p):return np.arange(len(p))
def ex(n):return np.full(n,-1,dtype=int)
class Study(old.Study):
    def __init__(self,i,cfg,r):
        super().__init__(i,cfg,r);hist0=P8/'run1'/str(i);self.th=rd(hist0/'frozen.npz');self.ok8=read(hist0/'adopt.json')
        self.mem381={};self.late381={};self.early381={};self.ok381={};self.owner=i
        for ki,k in enumerate(K):
            data,cost=self.history381(k);dump(self.d/(k+'_owned_failure_memory.npz'),data);save(self.d/(k+'_historical_cost.json'),cost)
            seed=cfg['seed']+i+1703*ki;mem=Memory(data,cfg,i,ki,seed+13);self.mem381[k]=mem
            for ar in ROLES:
                self.late381[k,ar]=Net(data['x'].shape[1]+3,3,cfg,seed+42)
                self.early381[k,ar]=Net(prev.CORE+1,10,cfg,seed+91)
        self.snap('memory')
    def branch(self,k,core,g,flip,ob):
        co=core.copy();co[:,M.D]=np.logical_xor(co[:,M.D].astype(bool),bool(flip));e=co[:,M.D].astype(bool)
        x=prev.design(co,prev.frame(ob),e,g);p=self.pb(k,x);s=p@m.LUT;idx=np.arange(len(g));nom=ob[:,9];v=money(s);v[idx,nom]=-np.inf;b=v.argmax(1)+1
        q=old.calibrate(*old.features(p,b,nom,g),self.th[k+'_matched']) if self.ok8[k+'_matched'] else s[idx,b-1];nat=b*(money(q)>0)
        local=np.zeros((len(g),5,3),np.float32);local[:,0,1]=1;local[:,1:]=s;local[idx,b]=q
        return nat,local
    def history381(self,k):
        r=P0/'run2';w=r/str(self.i);cfg=read(r/'start.json')['cfg'];data={};co=Counter()
        def put(n,a):data.setdefault(n,[]).append(np.asarray(a))
        t=k+'_'
        for j in range(cfg['waves']):
            d=w/f'{j:02}_practice';bef=rd(d/'before.npz');par=rd(d/'parent_issued.npz');q=rd(d/'inquiries_before_alternative.npz');iss=rd(d/'issued_packs.npz');z=rd(d/'observed.npz');f=rd(d/'factual.npz')[k]
            sel=q[t+'selected'];buy=q[t+'c_adaptive_buy'];pr=q[t+'adaptive_prop'];co.update(tickets=len(buy),logical_alternatives=3*len(buy),logical_steps=int(z[t+'steps'][rows(buy),buy].sum()))
            for flip in (0,1):
                jx=np.flatnonzero(buy==flip)
                if not len(jx):continue
                ls=sel[jx];g=bef['goal'][ls];assert np.all((f[ls]&g)==0)
                core=par[t+'core'][ls];ob=iss[t+'cf_obs'][jx] if flip else par[t+'obs'][ls];nat,local=self.branch(k,core,g,flip,ob);assert np.array_equal(nat,iss[t+'cf_parent'][jx] if flip else par[t+'parent'][ls])
                x1=early(core,g)
                for u in range(3):
                    a=iss[t+'menu'][jx,flip,u];zz=z[t+'z'][jx,flip,u];assert (zz>=0).all() and np.all(a!=ob[:,9]+1)
                    wt=1/pr[jx]/(np.where(a!=nat,2/3,1.) if flip else 1.)
                    for n,v in dict(x=action(x1,flip,ob,nat,local,a),label=label(f[ls],zz,g),group=group(g,flip,nat,a),weight=wt,root=bef['root'][ls],wave=np.full(len(a),j),flip=np.full(len(a),flip),mode=a,z=zz,zp=f[ls],goal=g).items():put(n,v)
        return {n:np.concatenate(a) for n,a in data.items()},dict(co)
    def snap(self,name):
        o={}
        for k in K:
            if name=='memory':
                mm=self.mem381[k];o[k+'_pool']=mm.pool
                for n,x in mm.h.snap().items():o[k+'_hist_'+n]=x
            else:
                for ar in ROLES:
                    net=(self.late381 if name=='late' else self.early381)[k,ar]
                    for n,x in net.snap().items():o[k+'_'+ar+'_'+n]=x
                    o[k+'_'+ar+'_steps']=net.steps
        dump(self.d/(name+'_frozen.npz'),o)
    def block(self,ph,w):
        A=ph=='explore';BB=ph=='practice';training=A or BB;blind=ph=='blind';cfg=self.cfg;d=self.d/f'{w:03}_{ph}';d.mkdir()
        with open(os.devnull,'w') as f:self.f=f;P=self.frame(ph,w);h=self.early_inputs(P,w,ph,d)
        ix=h['ix'];n=len(ix);ii=np.arange(n);g=h['goal'];pub=public(P,ix);rng=h['rng']
        sel=np.sort(rng.choice(n,min(n,cfg['tickets']),replace=False)) if training else ii
        un=rng.random((n,2));h1=prev.frame(pub['arr']);st={'sel':sel,'lottery':un,'paid':h['notice']};core={};x1={};es={};pol={};early_p={}
        for k in K:
            t=k+'_';xx=h['x'][k];e=h['b'][k]^(M.score(xx,h['p'][k],self.early[k])>0)
            hh=np.array([self.bk[k].get(prev.sig(v,gg,of),np.zeros(3,int)) for v,gg,of in zip(xx,g,pub['offer'])])
            core[k]=np.c_[xx,e,np.eye(4)[pub['offer']],h1,(hh[:,0]>0)&(hh[:,2]>0),np.log1p(hh.sum(1))]
            x1[k]=early(core[k],g);es[k]=e.astype(int);st[t+'early']=es[k];st[t+'core']=core[k]
            if not A:
                for ar in ROLES:
                    p,pp=self.early381[k,ar].pred(x1[k]);cmd=select_early(p);pol[k,ar]=cmd;early_p[k,ar]=p
                    st[t+ar+'_choice']=cmd;st[t+ar+'_p']=p;st[t+ar+'_parent_p']=pp
                    if blind:st[t+ar+'_used']=cmd if self.ok381[k,ar] else np.zeros(n,int)
        dump(d/'early_commit.npz',st) # no alternative has been reached, no future terminal seen
        obs={};epool={};modes={};branch={};mchoice={};mwithout={};xp={};terms={};lp={};random_a={}
        def get(l,e):
            key=int(l),int(e)
            if key not in obs:
                ep=self.reach(P,ix[l],int(e));p=ep.public();epool[key]=ep;obs[key]=[*p[0],p[1]]
            return obs[key]
        def request(k,ls,flip,aa):
            for l,a in zip(ls,aa):modes.setdefault((int(l),int(es[k][l])^flip),set()).add(int(a))
        for k in K:
            t=k+'_'
            for flip in (0,1):
                # Shadow states at t2 can never inform the t1 commit. The trial reaches only genuinely issued branches.
                ls=ii if (not flip or blind) else sel if training else np.flatnonzero(np.logical_or.reduce([pol[k,a]==2 for a in ROLES]))
                pre=t+str(flip)+'_';lp[pre+'ids']=ls
                if not len(ls):
                    branch[k,flip]=(ex(n),);continue
                ob=np.asarray([get(l,int(es[k][l])^flip) for l in ls],int);nat,local=self.branch(k,core[k][ls],g[ls],flip,ob)
                natall=ex(n);natall[ls]=nat;branch[k,flip]=(natall,);lp[pre+'obs']=ob;lp[pre+'natural']=nat;lp[pre+'local']=local
                if not flip:request(k,ls,flip,nat)
                elif blind:request(k,ls,flip,nat)
                if A:
                    chosenls=sel;pos=np.searchsorted(ls,sel);choices=np.broadcast_to(np.arange(5),(len(sel),5));ok=choices!=ob[pos,9,None]+1
                    if not flip:ok &= choices!=nat[pos,None]
                    opts=choices[ok].reshape(len(sel),4 if flip else 3);aa=opts[rows(sel),(un[sel,flip]*opts.shape[1]).astype(int)]
                    aa0=ex(n);aa0[sel]=aa;random_a[k,flip]=aa0;lp[pre+'sampled']=aa
                    request(k,sel,flip,aa);xf=action(x1[k][sel],flip,ob[pos],nat[pos],local[pos],aa);refs=self.mem381[k].refs(xf,group(g[sel],flip,nat[pos],aa))
                    for ar in ROLES:
                        xp[k,ar,flip]=np.c_[xf,refs[ar]]
                        lp[pre+ar+'_forward_p']=self.late381[k,ar].pred(xp[k,ar,flip])
                    lp[pre+'history_p']=refs['rfl'];lp[pre+'pooled_p']=refs['pooled']
                    continue
                # Build all and only public, legal-at-this-stage candidate scores (nominal duplicate is never issued).
                gg=g[ls];mats={};refs={}
                for a in range(5):
                    av=np.full(len(ls),a);xf=action(x1[k][ls],flip,ob,nat,local,av);mats[a]=xf;refs[a]=self.mem381[k].refs(xf,group(gg,flip,nat,av))
                for ar in ROLES:
                    pp=np.stack([self.late381[k,ar].pred(np.c_[mats[a],refs[a][ar]]) for a in range(5)],axis=1)
                    ca=select_late(pp,nat,ob[:,9],flip);full=ex(n);full[ls]=ca;mchoice[k,ar,flip]=full;lp[pre+ar+'_response']=ca;lp[pre+ar+'_p']=pp
                    if BB:ll=sel
                    elif blind:ll=ls
                    else:ll=ls[pol[k,ar][ls]==flip+1]
                    request(k,ll,flip,full[ll])
                    if blind and ar=='rfl':
                        qq=np.stack([self.late381[k,ar].pred(np.c_[mats[a],refs[a]['pooled']]) for a in range(5)],axis=1)
                        ca0=select_late(qq,nat,ob[:,9],flip);wv=ex(n);wv[ls]=ca0;mwithout[k,flip]=wv;lp[pre+'context_removed']=ca0
                        ll=ls[pol[k,ar][ls]==flip+1];request(k,ll,flip,wv[ll])
        dump(d/'late_commit.npz',lp)
        zmap={};co=Counter(opened=len(P['ids']),eligible=n,ticket_sites=len(sel),notice=h['reads']);raw={};vout={}
        with gzip.open(d/'routes.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
            for key,aset in sorted(modes.items()):
                l,e=key;prefix=None
                for a in sorted(aset):
                    ep=epool.pop(key) if key in epool else self.reach(P,ix[l],e);op=ep.public();assert [*op[0],op[1]]==obs[key]
                    ep.when=2;ep.move=a-1 if a else None;end=ep.finish();path=B.p.compact(end);z=int(end.result);tr=[[[int(j) for j in v[0]],int(v[1]),int(v[2])] for v in path]
                    assert tr[1][0]+[tr[1][1]]==pub['arr'][l].tolist() and tr[2][0]+[tr[2][1]]==obs[key]
                    if prefix is not None:assert prefix==tr[:2]
                    prefix=tr[:2];f.write(json.dumps([l,e,a,z,tr],separators=(',',':'))+'\n');zmap[l,e,a]=(z,len(tr));co.update(routes=1,route_steps=len(tr))
        assert not epool
        def readroute(k,inds,flip,aa):
            return np.asarray([zmap[int(l),int(es[k][l])^flip,int(a)] for l,a in zip(inds,aa)],int).reshape(-1,2)
        for ki,k in enumerate(K):
            t=k+'_';par=readroute(k,ii,0,branch[k,0][0]);zp=par[:,0];raw[t+'parent_z_steps']=par
            if A:
                ls=sel;y=[]
                for flip in (0,1):
                    pa=readroute(k,sel,flip,random_a[k,flip][sel]);raw[t+'random_'+str(flip)]=pa;y.append(label(zp[sel],pa[:,0],g[sel]))
                yy=np.concatenate(y)
                for ar in ROLES:
                    net=self.late381[k,ar];net.push(np.concatenate([xp[k,ar,j] for j in (0,1)]),yy);net.fit(sample(cfg,net.count(),self.i,w,1,ki))
                continue
            if BB:
                for ar in ROLES:
                    data=[readroute(k,sel,j,mchoice[k,ar,j][sel]) for j in (0,1)];lab=[label(zp[sel],pa[:,0],g[sel]) for pa in data];targets=np.c_[lab[0],lab[1],zp[sel]]
                    raw[t+ar+'_pair']=np.stack(data,1);net=self.early381[k,ar];net.push(x1[k][sel],targets);net.fit(sample(cfg,net.count(),self.i,w,2,ki))
                continue
            scores={}
            for ar in ROLES:
                ch=pol[k,ar];zz=par.copy();removed=par.copy()
                for j in (0,1):
                    li=ii[ch==j+1]
                    if len(li):
                        zz[li]=readroute(k,li,j,mchoice[k,ar,j][li])
                        if blind and ar=='rfl':removed[li]=readroute(k,li,j,mwithout[k,j][li])
                    if blind:raw[t+ar+'_branch'+str(j)]=readroute(k,ii,j,mchoice[k,ar,j])
                raw[t+ar+'_candidate']=zz;scores[ar]=int((label(zp,zz[:,0],g)-1).sum())
                if blind:
                    raw[t+ar+'_used']=zz if self.ok381[k,ar] else par
                    if ar=='rfl':raw[t+'rfl_context_removed']=removed
            if blind:raw[t+'changed_natural']=readroute(k,ii,1,branch[k,1][0])
            vout[k]=scores
        dump(d/'observed.npz',raw)
        # Complete ordinary non-opportunity tasks; all policies have identical behavior outside this interface.
        ff=P['f'];at={int(o):j for j,o in enumerate(ff['at'])};elig=set(ix);tails=[];more=0
        for pos,root in enumerate(P['ids']):
            j=at.get(pos)
            if j in elig:continue
            if j is None:
                w0=ff['ts'][pos];key=None if w0<0 else B.path_key(w0,ff['s0'][pos] if w0==0 else ff['s1'][pos])
            else:key=(1,int(P['a'][j])) if P['orig'][j] else None
            ep=ff['ep'][pos] if key is None else B.p.Port(*self.native_args(root),when=key[0],move=key[1]);end=ep.finish();tails.append([root,int(end.result),len(B.p.compact(end))]);more+=int(key is not None)
        tail=np.asarray(tails,int).reshape(-1,3);dump(d/'tail.npz',dict(root_z_steps=tail));pref=n+more;co.update(tail_steps=int(tail[:,2].sum()),prefix=pref,steps=co['route_steps']+pref+int(tail[:,2].sum()))
        self.free(P);save(d/'done.json',dict(physical=co,scores=vout));return co,vout
