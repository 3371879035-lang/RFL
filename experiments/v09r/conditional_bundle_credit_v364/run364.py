from base364 import *
from archive364 import HIST
from material364 import rd
from rfl_conditional_bundle_credit_v364 import observable,SwitchNet,signed,best
I=tuple(C['investigate']);CHOICE=tuple(C['choice'])
def match(perm,valid,co,go,orig,g,desired,qs):
    cells={}
    for j in perm:
        if valid[j]:cells.setdefault((int(co[j]),int(go[j]),bool(orig[j]),bool(g[j])),[]).append(int(j))
    chosen={k:np.zeros(len(g),bool) for k in qs};chosen['random']=np.zeros(len(g),bool)
    for idx in cells.values():
        n=int(desired[idx].sum());chosen['random'][idx[:n]]=True
        for k,q in qs.items():chosen[k][sorted(idx,key=q.__getitem__,reverse=True)[:n]]=True
    return chosen
def classify(net,H,h,m0,x,ok):
    X,m,ms,v=observable(H,H,h,m0,x);unique=ok&v.any(1);single=ok&v[:,(H['kind']&1)!=0].any(1)
    q={k:signed(n,X,k) for k,n in net.items()}
    Xs=observable(H,H,h,m0,x,swap=True)[0];q['S']=signed(net['F'],Xs,'F')
    g=ok&(m>0)
    flips={k:g^(unique&(a>0)) for k,a in q.items()};flips['F1']=g^(single&(q['F']>0));flips['G']=g
    return flips,q,ok[:,None]&(ms>0),unique,single
class Trial(Base):
    def __init__(self,i,stream,head,prior):
        super().__init__(i,stream,head,prior);self.nets={}
        for k in C['learn']:
            g=SwitchNet(C['hidden']);g.load_state_dict(torch.load(FIT/f'{i}_{k}.pt',map_location='cpu',weights_only=True));self.nets[k]=g.eval()
        g=ScopeGate();g.load_state_dict(torch.load(last.FIT/f'{i}_J.pt',map_location='cpu',weights_only=True));self.oldgate=g.eval()
    def inputs(self,ph,ids,practice,mem,s):
        f,a,q,phi,fields,gs,co,pre,d=self.get(ph,ids,practice,mem)
        row=dict(z=d,x=s['x'],pre=pre,u=s['u'],e=s['e'],b=influence(phi,s['phi'],mem.P))
        _,_,full,di=alternatives(self.head,row);pub=design(d,pre,full);h,l=self.counterexample_prior.read(pub)
        return f,a,fields,gs,co,pre,full,di==0,pre>0,pub,h,l,context(d,pre>0)
    def panel(self,ph,ids,mem,s,b,t,H,mid,chosen=None):
        f,a,fields,gs,co,pre,full,ok,act,pub,h,l,x=self.inputs(ph,ids,False,mem,s)
        m0=l@V;perm=self.grp.permutation(len(act))
        flips={'Z':np.zeros(len(a),bool),'O':ok&(m0>0)};scores={};cat={};common={}
        for k in I:
            st=H[k];ff,q,af,valid,single=classify(self.nets,st,h,m0,x,ok);cat[k]=af
            for nm,v in ff.items():flips[k+nm]=v
            for nm,v in q.items():scores[k+nm]=v
            j=history(st['h'],st['l'],st['x'],st['y'],st['W'],C['online_ridge'])
            jscore=predict({'J':self.oldgate},j,h,m0,x,False)[0]['J'];flips[k+'J']=ok&(jscore>0)
            common[k]=dict(valid=valid.tolist(),single=single.tolist())
            if ph=='blind':
                z,_,_,_,_=classify(self.nets,mid[k],h,m0,x,ok)
                for nm in ('G','F'):flips[k+nm+'3']=z[nm]
                eq=match(perm,valid,co,gs,act,ff['G'],ff['F']^ff['G'],{nm:q[nm] for nm in ('R','A','S')})
                for nm,mask in eq.items():flips[k+nm+'eq']=ff['G']^mask
                for nm in ('E','E1'):
                    j=chosen['fixed'][k+nm];flips[k+nm]=ff['G'] if j==-1 else af[:,j]
        send={k:act^v for k,v in flips.items()};roots=[ids[j] for j in f['at']]
        if ph=='blind':
            for which,nm in chosen['complete'].items():send[which]=send[nm]
        # Write actual prospective receiver bases and bit-packed actions of EVERY complete omission before outcomes.
        np.savez_compressed(EV/f'{self.i}_{b}_{ph}_sealed.npz',root=roots,h=h,l=l,x=x,ok=ok,orig=act,goal=gs,co=co,
            **{k:np.packbits(v,axis=1,bitorder='little') for k,v in cat.items()})
        log(self.f,'panel_seal',ph=ph,bout=b,anchor=t,ids=roots,**fields,pre=pre.tolist(),full=full.tolist(),perm=perm.tolist(),
            q={k:v.tolist() for k,v in scores.items()},scope=common,send={k:v.tolist() for k,v in send.items()},retained=chosen)
        ix={v:j for j,v in enumerate(f['at'])};y=np.zeros(len(a),int);bill=Counter()
        for z,rid in enumerate(ids):
            step=f['ts'][z];S=None if step<0 else path_key(step,f['s0'][z] if step==0 else f['s1'][z])
            o,arr=f['op'][z],f['arr'][z];bg=self.path(rid,ph,None,f['ep'][z],o,arr);j=ix.get(z)
            if j is not None:
                assert S is None
                rr=self.extra(rid,ph,(1,int(a[j])),o,arr,bg);y[j]=int(label(act[j],utility(bg[0],rr[0],gs[j])))
                bill.update(pairs=1,alt_steps=rr[1])
            elif S is not None:self.extra(rid,ph,S,o,arr,bg)
        tot={k:int(v.astype(int)@y) for k,v in flips.items()}
        dif={k:(mat.astype(int).T@y-tot[k+'G']).tolist() for k,mat in cat.items()}
        log(self.f,'panel_end',ph=ph,bout=b,relative=tot,all_omit_vs_full=dif,bill=dict(bill))
        return tot,dif
    def run(self):
        bags={ph:self.ids_for(ph) for ph in ('try','blind')}
        for b,t in enumerate(C['origins']):
            mem=self.start_at(t);s=rd(HIST/f'{self.i}_{b}_support.npz')
            H={k:rd(HIST/f'{self.i}_{b}_{k}_6.npz') for k in I};mid={k:rd(HIST/f'{self.i}_{b}_{k}_3.npz') for k in I}
            def subset(ph):
                n=C[ph+'_per_bout'];return bags[ph][b*n:(b+1)*n]
            res,dif=self.panel('try',subset('try'),mem,s,b,t,H,mid)
            fixed={}
            for k in I:
                mask=H[k]['mask'];bits=H[k]['kind'];v=np.array(dif[k])
                fixed[k+'E']=best(v,mask);fixed[k+'E1']=best(v,mask,(bits&1)!=0)
            choices={'keep':CHOICE,**{k+'F_or_G':(k+'G',k+'F') for k in I},**{k+'F_or_R':(k+'R',k+'F') for k in I}}
            selected=dict(complete={k:max(v,key=res.__getitem__) for k,v in choices.items()},fixed=fixed)
            log(self.f,'retain',bout=b,chosen=selected)
            self.panel('blind',subset('blind'),mem,s,b,t,H,mid,selected)
        out=dict(i=self.i,world=self.s.world,cost=dict(self.cost,total_steps=self.cost['steps']));log(self.f,'end',**out);return out
def work(i):
    try:
        setup_cpu();sc,pr=models(i)
        with gzip.open(EV/f'{i}.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:z=Trial(i,f,sc,pr).run()
        save(EV/f'{i}.json',z);print('complete',i,z['cost'],flush=True)
    except Exception:
        (EV/f'{i}_failure.txt').write_text(traceback.format_exc(),encoding='utf8');raise
def main():
    assert read(FIT/'exit.json')['complete'] and read(HIST/'exit.json')['complete'];EV.mkdir();st=time.monotonic();ok=False
    files=[E/'contract.json',E/'MODEL.md',E/'base364.py',Path(__file__),ROOT/'src/rfl_conditional_bundle_credit_v364/__init__.py',
        FIT/'exit.json',HIST/'exit.json',*sorted(HIST.glob('*.npz')),*sorted(FIT.glob('*.pt')),*(last.FIT/f'{i}_J.pt' for i in C['sources']),
        *(prev359.R/f'{i}_scope.pt' for i in C['sources']),*(prev361.R/f'{i}_prior.pt' for i in C['sources'])]
    save(EV/'start.json',dict(utc=old.m.utc(),pins=pin(files)))
    try:
        with ProcessPoolExecutor(max_workers=C['workers']) as p0:list(p0.map(work,C['sources']))
        ok=True
    finally:
        done=[i for i in C['sources'] if (EV/f'{i}.json').exists()];cc=Counter()
        for i in done:cc.update(read(EV/f'{i}.json')['cost'])
        ok=ok and len(done)==8 and cc['episodes']<=C['max_episodes'] and cc['steps']<=C['max_steps']
        save(EV/'exit.json',dict(complete=ok,done=done,cost=cc,seconds=time.monotonic()-st,utc=old.m.utc()))
    assert ok
if __name__=='__main__':main()
