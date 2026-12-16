from pathlib import Path
import sys,os,gzip,json
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[v]='1'
E=Path(__file__).resolve().parent;P5=E.parent/'lived_failure_scope_v375';sys.path.insert(0,str(P5))
import arena375 as v
from arena375 import B,M,read,save,rd,utc,np,public,Counter,K,dump
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from scipy.linalg import solve
C=read(E/'contract.json');R=E/'run1';A=('pre','post')
def sig(x,g,offer):return (np.ascontiguousarray(x,np.float64).tobytes(),int(g),int(offer))
def history(i):
    book={k:defaultdict(lambda:np.zeros(3,int)) for k in K};r=P5/'run1';w=read(r/'exit.json')['waves'];world=r/str(i)
    for j in range(w):
        for ph in ('life','map','test'):
            f=world/f'{j:03}_{ph}';p=rd(f/'before.npz')
            if ph=='life':a=rd(f/'actions.npz');s=rd(f/'replay_selection.npz');o=rd(f/'replay_results.npz')
            else:a=rd(f/'plans_and_predictions.npz');o=rd(f/'raw.npz')
            for k in K:
                t=k+'_contrast'
                if ph=='life':ix=s[t];x=a[k+'_X'];eff=o[t+'_effect']
                else:
                    ix=a[t+'_index'].ravel();x=a[k+'_x'];eff=(1-2*a[k+'_base'][ix].astype(int))*o['y'][np.searchsorted(o['rows'],ix)]
                for l,u in zip(ix,eff):book[k][sig(x[l],p['goal'][l],p['offer'][l])][int(u)+1]+=1
    return {k:dict(b) for k,b in book.items()}
def frame(vv):
    d=np.asarray(vv,int);return np.c_[d[:,1:8]/6.,(d[:,8]&1)!=0,(d[:,8]&2)!=0,np.eye(4)[d[:,9]]]
V=13;CORE=M.D+1+4+V+2
def design(c,v,early,goal):return np.c_[c,v,v*(2*early.astype(int)-1)[:,None],v*np.where(goal==1,1.,-1.)[:,None]]
def fit(X,Y,lam):
    A=X.T@X;return solve(A+np.diag(lam*(.02+np.diag(A)/len(X))),X.T@Y,assume_a='pos',check_finite=False)
def cmd(f,w):
    mu=np.clip(f@w,-1,1);return np.argmax(np.c_[np.zeros(len(mu)),mu],axis=1)
def pack(o):return [list(o[0]),int(o[1])]
class Learn:
    def __init__(self):
        self.x=[];self.res=[];self.a=[];self.b=[];self.y=[]
    def zeros(self):return np.zeros((CORE,V)),np.zeros((CORE+V*3,4))
    def fit(self,ar):
        if not self.x:return self.zeros()
        return fit(np.vstack(self.x),np.vstack(self.res),C['ridge']),fit(np.vstack(self.a if ar=='pre' else self.b),np.vstack(self.y),C['ridge'])
class Study(v.Study):
    def __init__(self,i,cfg,root):
        super().__init__(i,{**v.C,**cfg},root);self.bk=history(i);f=rd(P5/'run1'/str(i)/'frozen.npz')
        self.early={k:f[k+'_contrast_live'] for k in K};self.learn={k:Learn() for k in K};self.late={(k,a):self.learn[k].zeros() for k in K for a in A}
    def snapshot(self,p):
        r={}
        for (k,a),(g,w) in self.late.items():
            pred,net=self.learn[k].fit(a);t=k+'_'+a
            r[t+'_g']=g;r[t+'_w']=w;r[t+'_candidate_g']=pred;r[t+'_candidate_w']=net
        dump(p,r)
    def reach(self,P,j,e):
        pos=P['f']['at'][j];root=P['ids'][pos];move=int(P['a'][j]) if e else None
        ep=B.p.Port(*self.native_args(root),when=1,move=move);ep.step();ep.step()
        assert ep.live
        return ep
    def early_inputs(self,P,w,ph,folder):
        ix=P['ix'];n=len(ix);g=P['goal'][ix];rng=np.random.default_rng(np.random.SeedSequence([self.cfg['lottery'],self.i,w,list(self.cfg['phases']).index(ph)]))
        coin=rng.random(n);data={};temp={};masks={};un=np.zeros(n,bool);pub=public(P,ix);pub['coin']=coin
        for k in K:
            z,m0,b,tie=v.data(P['pred'][k],ix,self.b[k],self.beta[k]);r=v.alg.reply(z,b,m0,tie,self.b[k].freq,self.rep[k])
            num=self.layouts375[k]['loc'];gate=(b['b']*m0,r['value'])[num>>2];q=v.alg.plan(gate,coin,self.cfg['price'],self.cfg['slate']);masks[k]=q;un|=q
            temp[k]=z,num,(b,r);pub[k+'_loc_q']=q
        dump(folder/'before.npz',dict(**pub,notice_mask=un));s=self.notice(P,ix,un);X={};prior={};base={}
        for k in K:
            z,num,heads=temp[k];q=masks[k];j=np.flatnonzero(q);out=heads[(num>>1)&1]['a0'].copy();margin=heads[(num>>1)&1]['m']@self.b[k].freq
            out[j]=heads[num&1]['a'][j,s[j]-3];margin[j]=heads[num&1]['m'][j,s[j]-3];base[k]=out;X[k],prior[k]=M.features(z,out,q,s,margin)
        return dict(ix=ix,root=P['roots'][ix],goal=g,notice=s,rng=rng,x=X,p=prior,b=base,reads=int(un.sum()))
    def block(self,ph,w):
        cfg=self.cfg;train=ph=='practice';folder=self.d/f'{w:02}_{ph}';folder.mkdir();files={};stats={};extra=Counter()
        with gzip.open(folder/'routes.jsonl.gz','xt',encoding='utf8',compresslevel=1) as stream:
            self.f=stream;P=self.frame(ph,w);h=self.early_inputs(P,w,ph,folder);ix=h['ix'];n=len(ix);ids=np.arange(n);pub=public(P,ix);h1=frame(pub['arr']);start=Counter(self.cost);files['paid_notice']=h['notice']
            early={};core={};has={};case={};pars={};labels={};earlycmd={};rnd=h['rng'].random((2,n))
            for k in K:
                xx=h['x'][k];g=h['goal'];early[k]=h['b'][k]^(M.score(xx,h['p'][k],self.early[k])>0)
                hh=np.array([self.bk[k].get(sig(x,z,o),np.zeros(3,int)) for x,z,o in zip(xx,g,pub['offer'])]);amb=(hh[:,0]>0)&(hh[:,2]>0);has[k]=amb
                sk=np.flatnonzero(amb);want=cfg['tickets'];bonus=sk[np.argsort(rnd[0,sk])[:want//2]];rest=np.setdiff1d(ids,bonus)
                other=rest[np.argsort(rnd[1,rest])[:max(0,want-len(bonus))]];sel=np.sort(np.concatenate((bonus,other))).astype(int) if train else ids
                case[k]=sel;X=np.c_[xx,early[k],np.eye(4)[pub['offer']],h1,amb,np.log1p(hh.sum(1))]
                assert X.shape[1]==CORE;core[k]=X;t=k+'_';files[t+'core']=X;files[t+'h1']=h1;files[t+'early']=early[k];files[t+'prior_counts']=hh;files[t+'selection']=sel
                pars[k]={name:self.late[k,name] for name in A}
                if ph in ('trial','practice'):
                    for name in A:pars[k][name+'_new']=self.learn[k].fit(name)
                labels[k]=list(pars[k])+['masked','keep'];earlycmd[k]={}
                for name in labels[k]:
                    if name=='keep':earlycmd[k][name]=np.zeros(len(sel),int)
                    elif name=='masked' or name.startswith('pre'):
                        gp,ww=pars[k]['post' if name=='masked' else name];vf=h1[sel]+X[sel]@gp
                        earlycmd[k][name]=cmd(design(X[sel],vf,early[k][sel],g[sel]),ww)
                    if name in earlycmd[k]:files[t+name+'_precommit']=earlycmd[k][name]
                if train:files[t+'pre_issued_frame']=h1[sel]+X[sel]@pars[k]['pre_new'][0]
            dump(folder/'early_seal.npz',files)
            active_keys=sorted({(int(l),int(early[k][l])) for k in K for l in case[k]})
            at2={};eps={};pub2={};commands={};after={}
            for l,e in active_keys:
                ep=self.reach(P,ix[l],e);obs=ep.public();pub2[l,e]=np.array([*obs[0],obs[1]],int);eps[l,e]=ep
            for k in K:
                sel=case[k];p2=np.array([pub2[int(l),int(early[k][l])] for l in sel]);v2=frame(p2);at2[k]=v2;files2={};commands[k]=dict(earlycmd[k])
                for name in labels[k]:
                    if name.startswith('post'):
                        commands[k][name]=cmd(design(core[k][sel],v2,early[k][sel],h['goal'][sel]),pars[k][name][1])
                after[k+'_public_t2']=p2
                for name,vv in commands[k].items():after[k+'_'+name]=vv
            dump(folder/'reached_action_seal.npz',after)
            # Each requested mode is canonicalized only by the executing simulator. Early plans cannot see the t=2 nominal mode.
            modes={key:{0} for key in active_keys}
            for k in K:
                for t0,l in enumerate(case[k]):
                    key=(int(l),int(early[k][l]))
                    modes[key].update(range(5) if train else (int(a[t0]) for a in commands[k].values()))
            archive={};prefixes={};raw={};length={};actual={};traceprefix={}
            for l,e in active_keys:
                key=l,e;nom=int(pub2[key][9]);kset={0 if a==nom+1 else a for a in modes[key]}
                for a0 in sorted(kset):
                    ep=eps.pop(key) if a0==0 else self.reach(P,ix[l],e)
                    assert np.array_equal(pub2[key],np.array([*ep.public()[0],ep.public()[1]]))
                    ep.when=2;ep.move=None if not a0 else a0-1
                    end=ep.finish();tr=B.p.compact(end);rp=tr[:2]
                    if a0==0:traceprefix[key]=rp
                    else:assert rp==traceprefix[key]
                    assert tr[1][0]==pub['arr'][l,:9].tolist() and tr[1][1]==pub['arr'][l,9] and tr[2][0]==pub2[key][:9].tolist() and tr[2][1]==nom
                    raw[l,e,a0]=int(end.result);length[l,e,a0]=len(tr);actual[l,e,a0]=int(tr[2][2]);self.cost.update(episodes=1,steps=len(tr))
                    stream.write(json.dumps(dict(ev='late_path',root=int(h['root'][l]),early=e,late=a0,z=int(end.result),tr=tr),separators=(',',':'))+'\n')
                if nom+1 in modes[key]:
                    for arr in (raw,length,actual):arr[l,e,nom+1]=arr[l,e,0]
            for k in K:
                sel=case[k];sz=len(sel);ks=[(int(l),int(early[k][l])) for l in sel];s0=np.array([raw[key+(0,)] for key in ks]);g=h['goal'][sel]
                z=np.full((sz,5),-1);nstep=z.copy();ex=z.copy()
                for m in range(5):
                    for j,key in enumerate(ks):
                        if (*key,m) in raw:z[j,m]=raw[*key,m];nstep[j,m]=length[*key,m];ex[j,m]=actual[*key,m]
                archive[k+'_z']=z;archive[k+'_n']=nstep;archive[k+'_actual']=ex;stats[k]={}
                for name,choice in commands[k].items():
                    end=z[np.arange(sz),choice];assert np.min(end,initial=0)>=0
                    gain=np.array([B.utility(b,a,hg) for b,a,hg in zip(s0,end,g)],int)
                    stats[k][name]=dict(ordinary=len(P['ids']),eligible=sz,nonkeep=int((choice!=0).sum()),executed_different=int((ex[np.arange(sz),choice]!=ex[:,0]).sum()),better=int((gain>0).sum()),worse=int((gain<0).sum()),net=int(gain.sum()),known_conflict=int(has[k][sel].sum()))
                if train:
                    L=self.learn[k];Y=np.array([[B.utility(v0,zz,gg) for zz in row[1:]] for v0,row,gg in zip(s0,z,g)],float)
                    L.x.append(core[k][sel]);L.res.append(at2[k]-h1[sel]);L.a.append(design(core[k][sel],files[k+'_pre_issued_frame'],early[k][sel],g));L.b.append(design(core[k][sel],at2[k],early[k][sel],g));L.y.append(Y)
            dump(folder/'raw.npz',archive)
            # No added late intervention at unreached/non-eligible roots. Complete them in trial and evaluation.
            f=P['f'];at={int(z0):j for j,z0 in enumerate(f['at'])};allowed=set(map(int,ix));skipped=0;prefix_extra=0
            for z0,root in enumerate(P['ids']):
                j=at.get(z0)
                if j in allowed:continue
                if train:skipped+=1;continue
                if j is None:
                    t=f['ts'][z0];key=None if t<0 else B.path_key(t,f['s0'][z0] if t==0 else f['s1'][z0])
                else:key=(1,int(P['a'][j])) if P['orig'][j] else None
                ep=f['ep'][z0] if key is None else B.p.Port(*self.native_args(root),when=key[0],move=key[1])
                self.path(root,ph,key,ep,f['op'][z0],f['arr'][z0]);prefix_extra+=int(key is not None)
            co=Counter(self.cost)-start
            # Frame opening/reaching consumes one physical prefix per root; eligible routes are restarted under their actual two-stage controller.
            pref=len(P['ids']) if train else len(ix)+prefix_extra
            co.update(opened=len(P['ids']),prefix_extra=pref,physical_steps=co['steps']+pref,physical_early_reads=h['reads'],late_root_early=len(active_keys))
            self.free(P);save(folder/'done.json',dict(stats=stats,physical=co));return stats,co
    def run(self):
        tr=Counter();bl=Counter()
        for j in range(self.cfg['waves']):
            _,p=self.block('practice',j);tr.update(p);D,p=self.block('trial',j);tr.update(p);change={}
            for k in K:
                for a in A:
                    gain=D[k][a+'_new']['net']-D[k][a]['net'];change[k+'_'+a]=gain
                    if gain>0:self.late[k,a]=self.learn[k].fit(a)
            save(self.d/f'{j:02}_accept.json',change)
        self.snapshot(self.d/'frozen.npz')
        for j in range(self.cfg['blind_panels']):_,p=self.block('blind',j);bl.update(p)
        return dict(source=self.i,training=tr,blind=bl)
def worker(i):
    B.setup_cpu();return Study(i,C,R).run()
def main():
    R.mkdir();save(R/'start.json',dict(utc=utc(),pins=B.pin([Path(__file__),E/'contract.json',E/'MODEL.md',P5/'run1/exit.json',*[P5/'run1'/str(i)/'frozen.npz' for i in C['sources']]])))
    with ProcessPoolExecutor(max_workers=8) as pool:rr=list(pool.map(worker,C['sources']))
    save(R/'exit.json',dict(complete=True,utc=utc(),training=sum((Counter(r['training']) for r in rr),Counter()),blind=sum((Counter(r['blind']) for r in rr),Counter()),sources=rr))
if __name__=='__main__':main()
