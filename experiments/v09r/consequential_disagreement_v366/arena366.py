from common366 import *
class Arena(old.Arena):
    def __init__(self,i,stream):
        B.p.Study.__init__(self,i,io.StringIO())
        self.f=stream;self.seed=C['seed']+i;s=self.s
        s.seed=self.seed;s.arena=B.old.v.ChangingArena(self.seed);s.arena.set_world(s.world);s.modes={};self.ids={}
        for j,(ph,(start,n)) in enumerate(C['banks'].items()):
            bags=[s.arena.allocate(start+h*C['stride'],n,z) for h,z in enumerate(C['zones'])]
            ids=self.ids[ph]=[r for row in zip(*bags) for r in row]
            s.modes.update(zip(ids,B.old.m.old.prev.prev.old.old.prev.slots(self.seed*53+137*j,len(ids)),strict=True))
            if ph.endswith('_tight'):
                for r in ids:s.arena.specs[r]=B.legacy_tight(s.arena.specs[r])
        for a in ('N','W'):B.load(self.proposers[a].net,B.p.R/f'{i}_actor_{a}.npz')
        B.load(self.timers['A'].net,B.p.R/f'{i}_A_4608.npz')
        self.prior350=B.Challenger(self.seed,B.old.C['lr']);B.load(self.prior350.net,B.old.R/f'{i}_A_{B.old.LAST}.npz')
        self.kept349=read(B.p.R/f'{i}.json')['keep']['A']
        self.priors={'A':B.ProposalHead(self.seed,B.v353.C['lr'])};B.load(self.priors['A'].net,B.v353.R/f'{i}_A_{B.v353.LAST}.npz')
        self.calibrators={'F':B.Calibrator(self.seed,B.ancestor.C['lr'])};B.load(self.calibrators['F'].net,B.ancestor.R/f'{i}_F_{B.ancestor.LAST}.npz')
        self.inc=B.Learner(self.seed,B.ancestor.C['lr']);self.chal=B.Learner(self.seed,B.ancestor.C['lr'])
        B.load(self.inc.net,B.v355.R/f'{i}_U_{B.v355.LAST}.npz');B.load(self.chal.net,B.v356.R/f'{i}_G_{B.v356.LAST}.npz')
        self.fr=B.Ranker(B.v357.C['rank_lr'],B.v357.C['prior_precision']);B.load(self.fr.net,B.v357.R/f'{i}_T_{B.v357.LAST}.npz')
        self.hist=B.Calibrator(self.seed,B.v357.C['gate_lr']);B.load(self.hist.net,B.v357.R/f'{i}_gate_{B.v357.LAST}.npz')
        self.head,self.counterexample_prior=B.models(i)
        self.mnet=Consequence();self.mnet.load_state_dict(torch.load(FIT/f'{i}.pt',weights_only=True,map_location='cpu'));self.mnet.eval()
        log(self.f,'origin',i=i,seed=self.seed,world=s.world)
    def pre(self,ph,b,t,H,s):
        n=C['per_bout'][ph];ids=self.ids_for(ph)[b*n:(b+1)*n]
        mem=self.start_at(t);f,a,q,phi,fields,gs,co,pre,d=self.get(ph,ids,False,mem)
        row=dict(z=d,x=s['x'],pre=pre,u=s['u'],e=s['e'],b=B.influence(phi,s['phi'],mem.P))
        _,_,full,di=B.alternatives(self.head,row);h,l=self.counterexample_prior.read(B.design(d,pre,full))
        orig=pre>0;ok=di==0;assert np.array_equal(ok,orig==(full>0))
        X=d[:,:36].astype('f');m,mu=self.mnet.forecast(X);M={};size={}
        for k,Hk in H.items():
            v=np.vstack((Hk['W']@V,Hk['vec']))
            M[k]=orig[:,None]^(ok[:,None]&((l@V)[:,None]+h@v.T>0))
            size[k]=np.r_[0,Hk['mask'].sum(1)]
        roots=[ids[z] for z in f['at']]
        np.savez_compressed(EV/f'{self.i}_{b}_{ph}.npz',root=roots,h=h,l=l,ok=ok,orig=orig,goal=gs,x=X,m=m,mu=mu,
            **{k:np.packbits(v,axis=1,bitorder='little') for k,v in M.items()})
        log(self.f,'pre',ph=ph,bout=b,anchor=t,ids=roots,**fields,pre=pre.tolist(),full=full.tolist())
        return dict(ids=ids,f=f,a=a,goal=gs,ok=ok,orig=orig,roots=roots,M=M,sizes=size,m=m,mu=mu)
    def public_panel_plan(self,P):
        var=np.zeros(len(P['orig']),bool)
        for M in P['M'].values():var|=(M!=P['orig'][:,None]).any(1)
        sentinel=np.zeros(len(var),bool);sentinel[np.flatnonzero(P['ok']&~var)[::8]]=True
        return var|sentinel
    def measure(self,ph,P):
        f=P['f'];at={int(z):j for j,z in enumerate(f['at'])}
        paired=self.public_panel_plan(P);ex=0;ys=[]
        log(self.f,'scope',ph=ph,pair=np.flatnonzero(paired).tolist())
        for z,r in enumerate(P['ids']):
            j=at.get(z)
            if j is not None and paired[j]:
                ys.append(self.paired(ph,P,j)[0]);continue
            if j is None:
                step=f['ts'][z];key=None if step<0 else B.path_key(step,f['s0'][z] if step==0 else f['s1'][z])
            else:key=(1,int(P['a'][j])) if P['orig'][j] else None
            if key is None:self.path(r,ph,None,f['ep'][z],f['op'][z],f['arr'][z])
            else:
                # The original public one-step screen is not this intervention's re-start. Charge it once.
                port=B.p.Port(*self.native_args(r),when=key[0],move=key[1])
                self.path(r,ph,key,port,f['op'][z],f['arr'][z]);ex+=1
        return paired,np.array(ys,dtype=int),ex
