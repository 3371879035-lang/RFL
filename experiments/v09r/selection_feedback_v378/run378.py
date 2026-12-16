from pathlib import Path
import os,sys,json,gzip,time
for e in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[e]='1'
E=Path(__file__).resolve().parent;P7=E.parent/'consequence_inquiry_v377';sys.path.insert(0,str(P7))
import arena377 as last
from arena377 import prev,np,B,M,rd,read,save,dump,utc,K,public,Counter,m
import torch
from scipy.optimize import minimize
from scipy.special import logsumexp
from concurrent.futures import ProcessPoolExecutor
C=read(E/'contract.json');Q=('uniform','matched')
def at(p):
    v=p[...,2]-p[...,0];return v
def calibrate(x,logp,theta):
    z=logp+x@theta;return np.exp(z-logsumexp(z,axis=-1,keepdims=True))
def adjust(xs,logs,ys,theta,lam):
    x=np.vstack(xs);p=np.vstack(logs);y=np.eye(3)[np.concatenate(ys)+1];shape=theta.shape
    def f(v):
        b=v.reshape(shape);s=p+x@b;lp=s-logsumexp(s,axis=1,keepdims=True);err=np.exp(lp)-y
        return -(lp*y).sum()+.5*lam*(v@v),(x.T@err+lam*b).ravel()
    ans=minimize(f,theta.ravel(),jac=True,method='L-BFGS-B',options=dict(maxiter=150,ftol=1e-12))
    if not ans.success:raise RuntimeError(ans.message)
    return ans.x.reshape(shape)
def features(pb,a,nom,g):
    i=np.arange(len(a));s=pb@m.LUT;v=at(s);v[i,nom]=-np.inf;this=v[i,a-1].copy();v[i,a-1]=-np.inf
    selected=s[i,a-1];pro=pb[i,a-1]
    x=np.c_[np.ones(len(a)),selected[:,2],selected[:,0],pro[:,1:10].sum(1),pro[:,10:].sum(1),this-v.max(1),(g==1).astype(float),np.eye(4)[a-1]]
    return x,np.log(selected.astype(float).clip(1e-12))
class Study(prev.Study):
    def __init__(self,i,cfg,root):
        super().__init__(i,cfg,root);f=rd(P7/'run1'/str(i)/'frozen.npz');self.frozen378={}
        self.table378={(k,q):([],[],[]) for k in K for q in Q};self.theta378={(k,q):np.zeros((11,3)) for k in K for q in Q};self.use378={}
        for k in K:
            key=k+'_inquiry_joint_';assert not bool(f[key+'keep_only'])
            net=m.Head(prev.CORE+3*prev.V,last.C['width']);net.load_state_dict({n:torch.from_numpy(f[key+'live_'+n]) for n in net.state_dict()})
            self.frozen378[k]=net,f[key+'center'],f[key+'scale']
    def pb(self,k,x):
        net,mu,sd=self.frozen378[k]
        with torch.no_grad():return net(torch.from_numpy((x.astype('f')-mu)/sd)).exp().numpy()
    def block(self,ph,w):
        train=ph=='practice';d=self.d/f'{w:02}_{ph}';d.mkdir();cfg=self.cfg
        with open(os.devnull,'w') as stream:self.f=stream;P=self.frame(ph,w);h=self.early_inputs(P,w,ph,d)
        ix=h['ix'];p=public(P,ix);h1=prev.frame(p['arr']);n=len(ix);rng=h['rng'];sel=np.sort(rng.choice(n,min(n,cfg['tickets']),replace=False)) if train else np.arange(n);g=h['goal'][sel];un=rng.random(len(sel))
        kks={};cores={};sealed={'sel':sel,'early_paid':h['notice'],'lottery':un};allkeys=set()
        for k in K:
            x=h['x'][k];early=h['b'][k]^(M.score(x,h['p'][k],self.early[k])>0)
            hh=np.array([self.bk[k].get(prev.sig(xx,gg,o),np.zeros(3,int)) for xx,gg,o in zip(x,h['goal'],p['offer'])]);amb=(hh[:,0]>0)&(hh[:,2]>0)
            cores[k]=np.c_[x,early,np.eye(4)[p['offer']],h1,amb,np.log1p(hh.sum(1))][sel]
            sealed[k+'_early']=early[sel];sealed[k+'_core']=cores[k];kks[k]=[(int(l),int(early[l])) for l in sel];allkeys.update(kks[k])
        dump(d/'early.npz',sealed)
        eps={};obs={};modes={key:{0} for key in allkeys}
        for l,e in sorted(allkeys):
            ep=self.reach(P,ix[l],e);ob=ep.public();eps[l,e]=ep;obs[l,e]=[*ob[0],ob[1]]
        issued={};infos={};ids=np.arange(len(sel))
        for k in K:
            keylist=kks[k];ob=np.array([obs[b] for b in keylist]);nom=ob[:,9];e=sealed[k+'_early'];x=prev.design(cores[k],prev.frame(ob),e,g);pb=self.pb(k,x);s=pb@m.LUT;val=at(s);val[ids,nom]=-np.inf;best=np.argmax(val,axis=1)+1
            many=np.tile(np.arange(1,5),(len(sel),1));opts=many[many!=nom[:,None]+1].reshape(-1,3);rand=opts[ids,(un*3).astype(int)]
            sites={'uniform':rand,'matched':best};xbest,pbest=features(pb,best,nom,g);orig=at(s[ids,best-1])>0
            qbest={q:calibrate(xbest,pbest,self.theta378[k,q]) for q in Q};acts={'base':best*orig,'keep':np.zeros(len(sel),int)}
            plan={};tt=k+'_';issued[tt+'obs']=ob;issued[tt+'p']=pb;issued[tt+'best']=best;issued[tt+'uniform']=rand
            for q in Q:
                plan[q]=features(pb,sites[q],nom,g);issued[tt+q+'_trial_p']=calibrate(*plan[q],self.theta378[k,q]);issued[tt+q+'_best_p']=qbest[q];issued[tt+q+'_theta']=self.theta378[k,q]
                cand=best*(at(qbest[q])>0);acts[q+'_candidate']=cand
                if ph=='blind':acts[q]=cand if self.use378[k,q] else acts['base']
            for nm,a in acts.items():issued[tt+'c_'+nm]=a
            for j,key in enumerate(keylist):
                modes[key].add(int(best[j]))
                if train:modes[key].add(int(rand[j]))
            infos[k]=(best,sites,plan,acts)
        dump(d/'issued.npz',issued)
        zmap={};nsteps=0
        with gzip.open(d/'routes.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
            for l,e in sorted(allkeys):
                key=l,e;prefix=None
                for a in sorted(modes[key]):
                    ep=eps.pop(key) if a==0 else self.reach(P,ix[l],e);pub=ep.public();assert [*pub[0],pub[1]]==obs[key]
                    ep.when=2;ep.move=a-1 if a else None;end=ep.finish();tr=B.p.compact(end)
                    if a==0:prefix=tr[:2]
                    assert prefix==tr[:2] and tr[2][0]+[tr[2][1]]==obs[key]
                    z=int(end.result);nsteps+=len(tr);zmap[l,e,a]=(z,len(tr));f.write(json.dumps([l,e,a,z,[z1[2] for z1 in tr]],separators=(',',':'))+'\n')
        labs={};values={};stats={}
        for k in K:
            best,sites,plan,acts=infos[k];kk=kks[k];z0=np.array([zmap[(*key,0)][0] for key in kk]);labs[k+'_keep']=z0;gg={}
            for q in (Q if train else ('matched',)):
                xx,log=plan[q];ac=sites[q];z=np.array([zmap[(*key,int(a))][0] for key,a in zip(kk,ac)]);y=np.array([B.utility(b,zz,goal) for b,zz,goal in zip(z0,z,g)],int);labs[k+'_'+q+'_z']=z
                gg[q]=y
                if train:
                    table=self.table378[k,q];table[0].append(xx);table[1].append(log);table[2].append(y);self.theta378[k,q]=adjust(*table,self.theta378[k,q],cfg['penalty'])
            benefit=gg['matched'];values[k]={nm:int((benefit*(a!=0)).sum()) for nm,a in acts.items()}
            stats[k]=dict(n=len(g),actual_best_better=int((benefit>0).sum()),actual_best_worse=int((benefit<0).sum()),nets=values[k])
        dump(d/'outcomes.npz',labs)
        ff=P['f'];idx={int(z):j for j,z in enumerate(ff['at'])};eligible=set(map(int,ix));tail=[];more=0
        if not train:
            for pos,root in enumerate(P['ids']):
                j=idx.get(pos)
                if j in eligible:continue
                if j is None:
                    t=ff['ts'][pos];key=None if t<0 else B.path_key(t,ff['s0'][pos] if t==0 else ff['s1'][pos])
                else:key=(1,int(P['a'][j])) if P['orig'][j] else None
                ep=ff['ep'][pos] if key is None else B.p.Port(*self.native_args(root),when=key[0],move=key[1]);end=ep.finish();tail.append([root,int(end.result),len(B.p.compact(end))]);more+=int(key is not None)
            dump(d/'ordinary_tail.npz',dict(root_z_steps=np.array(tail,int).reshape(-1,3)))
        pref=len(P['ids']) if train else len(ix)+more;nt=sum(row[2] for row in tail);co=Counter(opened=len(P['ids']),eligible=len(ix),route_steps=nsteps,paired_routes=len(zmap),tail_routes=len(tail),tail_steps=nt,prefix=pref,steps=nsteps+nt+pref,early_reads=h['reads'])
        self.free(P);save(d/'done.json',dict(physical=co,stats=stats));return co,values
    def run(self):
        tr=Counter();bl=Counter()
        for w in range(self.cfg['waves']):co,_=self.block('practice',w);tr.update(co)
        co,s=self.block('trial',0);tr.update(co)
        for k in K:
            for q in Q:self.use378[k,q]=s[k][q+'_candidate']>s[k]['base']
        save(self.d/'adopt.json',{k+'_'+q:self.use378[k,q] for k in K for q in Q});dump(self.d/'frozen.npz',{k+'_'+q:self.theta378[k,q] for k in K for q in Q})
        for w in range(self.cfg['blind_panels']):co,_=self.block('blind',w);bl.update(co)
        return dict(source=self.i,training=tr,blind=bl)
def worker(arg):
    i,cfg,root=arg;B.setup_cpu();return Study(i,cfg,root).run()
def main():
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');a=ap.parse_args();cfg=C.copy();r=E/('wire1' if a.wire else 'run1')
    if a.wire:cfg.update(seed=37877392,lottery=37812491,sources=[0],phases=dict(practice=180,trial=180,blind=180),starts=dict(practice=534000000,trial=540000000,blind=546000000),tickets=8,waves=2,blind_panels=1)
    r.mkdir();t0=time.monotonic();save(r/'start.json',dict(utc=utc(),cfg=cfg,pins=B.pin([E/'contract.json',E/'MODEL.md',Path(__file__),P7/'model377.py',P7/'run1/exit.json',*[P7/'run1'/str(i)/'frozen.npz' for i in cfg['sources']]])))
    with ProcessPoolExecutor(max_workers=len(cfg['sources'])) as pool:rows=list(pool.map(worker,[(i,cfg,r) for i in cfg['sources']]))
    save(r/'exit.json',dict(complete=True,utc=utc(),elapsed=time.monotonic()-t0,training=sum((z['training'] for z in rows),Counter()),blind=sum((z['blind'] for z in rows),Counter()),sources=rows))
if __name__=='__main__':main()
