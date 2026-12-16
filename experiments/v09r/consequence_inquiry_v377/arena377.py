from pathlib import Path
import os,sys,json,gzip
for env in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[env]='1'
E=Path(__file__).resolve().parent;P6=E.parent/'reached_response_v376'
sys.path.insert(0,str(P6))
import run376 as prev
from run376 import v,B,M,read,save,rd,utc,np,public,Counter,K,dump
import model377 as m
from contextlib import nullcontext
C=read(E/'contract.json');Q=('uniform','inquiry');A=('scalar','joint')
def warm_table(i,k):
    xs=[];ms=[];ts=[]
    for w in range(prev.C['waves']):
        dd=P6/'run1'/str(i)/f'{w:02}_practice';p=rd(dd/'before.npz');s=rd(dd/'early_seal.npz');late=rd(dd/'reached_action_seal.npz');r=rd(dd/'raw.npz')
        tr={}
        with gzip.open(dd/'routes.jsonl.gz','rt',encoding='utf8') as f:
            for line in f:
                a=json.loads(line)
                if a['ev']=='late_path':tr[a['root'],a['early'],a['late']]=[int(row[2]) for row in a['tr']]
        t=k+'_';sel=s[t+'selection'];core=s[t+'core'][sel];early=s[t+'early'][sel];pub2=late[t+'public_t2'];nom=pub2[:,9];g=p['goal'][sel];roots=p['root'][sel]
        X=prev.design(core,prev.frame(pub2),early,g).astype('f');z=r[t+'z']
        for j,(root,e) in enumerate(zip(roots,early)):
            key=int(root),int(e);a0=tr[(*key,0)]
            for a in range(1,5):
                if a==nom[j]+1:continue
                d=m.difference(a0,tr[(*key,a)]);label=m.code(d,int(z[j,0]),int(z[j,a]),int(g[j]))
                assert m.U[label]==B.utility(z[j,0],z[j,a],g[j])
                xs.append(X[j]);ms.append(a);ts.append(label)
    return np.asarray(xs,np.float32),np.array(ms,int),np.array(ts,int)
def counter(seed,i,w,phase):return np.random.default_rng(np.random.SeedSequence([seed,i,w,phase]))
def suffix(a,b):return a+'_'+b
class Study(prev.Study):
    def __init__(self,i,cfg,root):
        super().__init__(i,cfg,root);self.nets377={};self.retained377={};self.owned377={};self.shadow377={};self.old376=rd(P6/'run1'/str(i)/'frozen.npz');self.stale_joint={}
        rec={}
        for ki,k in enumerate(K):
            hist=warm_table(i,k);rs=counter(cfg['lottery'],i,ki,89);inds=rs.integers(len(hist[1]),size=(cfg['warm_steps'],cfg['batch']))
            models={}
            for a in A:
                f=m.Fit(cfg['seed']+i+100*ki,cfg,hist,a);f.fit(hist,inds);models[a]=f
            for q in Q:
                self.owned377[k,q]=hist
                for a in A:
                    key=k,q,a;self.nets377[key]=models[a].clone();self.retained377[key]=None
            rec[k]=dict(pairs=len(hist[1]),counts=np.bincount(hist[2],minlength=19).tolist())
        save(self.d/'warm.json',rec)
    def freeze(self):
        out={}
        for (k,q,a),net in self.nets377.items():
            pre='_'.join((k,q,a))+'_';out[pre+'center']=net.center;out[pre+'scale']=net.scale
            for name,p in net.frozen().items():out[pre+'proposal_'+name]=p.numpy()
            out[pre+'keep_only']=self.retained377[k,q,a] is None
            if self.retained377[k,q,a] is not None:
                for name,p in self.retained377[k,q,a].items():out[pre+'live_'+name]=p.numpy()
        dump(self.d/'frozen.npz',out)
    def update(self,k,w,x,queries,labels):
        cfg=self.cfg;before={};sz=len(x)
        for q in Q:
            n=len(self.owned377[k,q][1]);rs=counter(cfg['lottery'],self.i,w,190+list(K).index(k))
            ii,shadowii=m.schedule(rs,n,sz,cfg['steps'],cfg['batch']);hist=self.owned377[k,q];data=m.merge(hist,(x,queries[q],labels[q]))
            for a in A:
                net=self.nets377[k,q,a]
                if (q,a)==('inquiry','joint'):
                    shadow=net.clone();shadow.fit(hist,shadowii);self.shadow377[k]=shadow.frozen()
                net.fit(data,ii)
            self.owned377[k,q]=data
    def block(self,ph,w):
        cfg=self.cfg;train=ph=='practice';trial=ph=='trial';pdir=self.d/f'{w:03}_{ph}';pdir.mkdir()
        # The inherited environment's verbose proposal diagnostics do not enter a learner. Raw paid routes are saved below.
        with open(os.devnull,'w',encoding='utf8') as unused:
            self.f=unused;P=self.frame(ph,w);h=self.early_inputs(P,w,ph,pdir)
        ix=h['ix'];n=len(ix);rng=h['rng'];pub=public(P,ix);h1=prev.frame(pub['arr']);g0=h['goal']
        sel=np.sort(rng.choice(n,min(n,cfg['tickets']),replace=False)) if train else np.arange(n)
        common_u=rng.random(len(sel));coin=rng.random(len(sel));hi={};core={};eout={'paid_notice':h['notice'],'sel':sel}
        for k in K:
            xx=h['x'][k];e=h['b'][k]^(M.score(xx,h['p'][k],self.early[k])>0);hh=np.array([self.bk[k].get(prev.sig(x,g,o),np.zeros(3,int)) for x,g,o in zip(xx,g0,pub['offer'])])
            amb=(hh[:,0]>0)&(hh[:,2]>0);core[k]=np.c_[xx,e,np.eye(4)[pub['offer']],h1,amb,np.log1p(hh.sum(1))]
            hi[k]=e[sel];eout[k+'_early']=e;eout[k+'_core']=core[k][sel]
        dump(pdir/'early.npz',eout)
        keys=sorted({(int(l),int(e)) for k in K for l,e in zip(sel,hi[k])});eps={};at2={};modes={key:{0} for key in keys};seal={};info={}
        for l,e in keys:
            ep=self.reach(P,ix[l],e);p=ep.public();eps[l,e]=ep;at2[l,e]=[*p[0],p[1]]
        for k in K:
            keylist=[(int(l),int(e)) for l,e in zip(sel,hi[k])];obs=np.array([at2[key] for key in keylist]);nom=obs[:,9].astype(int)
            x=prev.design(core[k][sel],prev.frame(obs),hi[k],g0[sel]);xx=x.astype('f');ids=np.arange(len(x))
            opts=np.tile(np.arange(1,5),(len(x),1));opts=opts[opts!=nom[:,None]+1].reshape(-1,3)
            unif=opts[ids,(3*common_u).astype(int)]
            cmds={};prob={};t=k+'_';seal[t+'obs']=obs;seal[t+'u01']=common_u;seal[t+'coin']=coin;seal[t+'audit']=unif
            for q in Q:
                for a in A:
                    f=self.nets377[k,q,a];ar=suffix(q,a);pb=f.proba(xx);prob[q,a]=pb;seal[t+ar+'_p']=pb
                    if not train:
                        keep=self.retained377[k,q,a];cmds[ar]=np.zeros(len(x),int) if keep is None else m.choose(f.proba(xx,keep),nom)
                        cmds[ar+'_candidate']=m.choose(pb,nom)
            targeted=m.query_rank(prob['inquiry','joint'],prob['inquiry','scalar'],nom);qry={'uniform':unif,'inquiry':np.where(coin<.5,unif,targeted)}
            seal[t+'target']=targeted;seal[t+'sample_prob']=1/6.+.5*(qry['inquiry']==targeted)
            for q,ch in qry.items():seal[t+q+'_query']=ch
            if k in self.shadow377:
                bs=self.nets377[k,'inquiry','joint'].proba(xx,self.shadow377[k]);alt=m.query_rank(bs,prob['inquiry','scalar'],nom)
                seal[t+'olddata_target']=alt;seal[t+'olddata_query']=np.where(coin<.5,unif,alt)
                if trial:cmds['olddata_candidate']=m.choose(bs,nom);seal[t+'olddata_p']=bs
            if not train:
                cmds['keep']=np.zeros(len(x),int);cmds['old376']=prev.cmd(x,self.old376[k+'_post_w'])
                if ph=='blind':cmds['audit']=unif
            for name,ch in cmds.items():seal[t+'c_'+name]=ch
            for j,key in enumerate(keylist):
                material=[qry[q][j] for q in Q] if train else [z[j] for z in cmds.values()]
                modes[key].update(int(a) for a in material if a!=nom[j]+1)
            info[k]=(keylist,xx,nom,qry,cmds)
        dump(pdir/'predictions.npz',seal)  # no candidate outcome has been read yet
        route={};nsteps=0;physical=Counter(opened=len(P['ids']),eligible=len(ix),physical_early_reads=h['reads'])
        with gzip.open(pdir/'routes.jsonl.gz','xt',encoding='utf8',compresslevel=1) as log:
            for l,e in keys:
                key=l,e;prefix=None;observed=at2[key]
                for a in sorted(modes[key]):
                    ep=eps.pop(key) if a==0 else self.reach(P,ix[l],e);p=ep.public();assert [*p[0],p[1]]==observed
                    ep.when=2;ep.move=a-1 if a else None;end=ep.finish();trace=B.p.compact(end)
                    if a==0:prefix=trace[:2]
                    assert prefix==trace[:2] and trace[2][0]+[trace[2][1]]==observed
                    actions=[s[2] for s in trace];z=int(end.result);route[l,e,a]=(z,actions);nsteps+=len(actions)
                    log.write(json.dumps([int(l),e,a,z,actions],separators=(',',':'))+'\n')
        physical.update(eligible_routes=len(route),eligible_route_steps=nsteps);stats={};rs={};trialscore={}
        for k in K:
            keylist,xx,nom,qry,cmds=info[k];N=len(xx);matrix=np.full((N,5),-1,np.int8);zmat=matrix.copy();nmat=np.zeros((N,5),int)
            for j,key in enumerate(keylist):
                z0,b=route[(*key,0)];g=int(g0[sel[j]])
                for a in modes[key]:
                    z,acts=route[(*key,a)];d=m.difference(b,acts);label=m.code(d,z0,z,g)
                    assert m.U[label]==B.utility(z0,z,g)
                    matrix[j,a]=label;zmat[j,a]=z;nmat[j,a]=len(acts)
                for mat in (matrix,zmat,nmat):mat[j,nom[j]+1]=mat[j,0]
            t=k+'_';rs[t+'label']=matrix;rs[t+'z']=zmat;rs[t+'n']=nmat;ids=np.arange(N)
            if train:
                labs={q:matrix[ids,ar].astype(int) for q,ar in qry.items()};assert all(np.all(v0>=0) for v0 in labs.values())
                self.update(k,w,xx,qry,labs)
            else:
                stats[k]={};trialscore[k]={}
                for name,ca in cmds.items():
                    lb=matrix[ids,ca];assert np.min(lb)>=0
                    u=m.U[lb];total=int(u.sum());stats[k][name]=dict(net=total,better=int((u>0).sum()),worse=int((u<0).sum()),commands=int(((ca!=0)&(ca!=nom+1)).sum()))
                    trialscore[k][name]=total
        dump(pdir/'outcomes.npz',rs)
        f=P['f'];at={int(pos):j for j,pos in enumerate(f['at'])};included=set(map(int,ix));more=0;rest=[];rsteps=0
        if not train:
            for pos,root in enumerate(P['ids']):
                j=at.get(pos)
                if j in included:continue
                if j is None:
                    t=f['ts'][pos];key=None if t<0 else B.path_key(t,f['s0'][pos] if t==0 else f['s1'][pos])
                else:key=(1,int(P['a'][j])) if P['orig'][j] else None
                ep=f['ep'][pos] if key is None else B.p.Port(*self.native_args(root),when=key[0],move=key[1])
                end=ep.finish();nt=len(B.p.compact(end));rsteps+=nt;rest.append((root,int(end.result),nt));more+=int(key is not None)
            dump(pdir/'ordinary_tail.npz',dict(root_z_steps=np.asarray(rest,dtype=int).reshape(-1,3)))
        pr=len(P['ids']) if train else len(ix)+more
        physical.update(ordinary_tail_routes=len(rest),ordinary_tail_steps=rsteps,prefix_overhead=pr,physical_steps=nsteps+rsteps+pr,completed_routes=len(route)+len(rest))
        self.free(P);save(pdir/'done.json',dict(physical=physical,stats=stats));return physical,trialscore
    def wave(self,w):
        c,_=self.block('practice',w);co,stats=self.block('trial',w);c.update(co);d={}
        for k in K:
            for q in Q:
                for a in A:
                    name=suffix(q,a);gain=stats[k][name+'_candidate']-stats[k][name];d[k+'_'+name]=gain
                    if gain>0:self.retained377[k,q,a]=self.nets377[k,q,a].frozen()
        save(self.d/f'{w:03}_adoption.json',d);return c
