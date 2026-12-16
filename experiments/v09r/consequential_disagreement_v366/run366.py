from arena366 import *
def cuts(cost):
    return dict(n6=6,n12=12,n18=18,s320=max(j for j,w in enumerate(cost) if w<=320))
class EpisodeStudy(Arena):
    def investigate(self,b,P):
        meta={};state={};prior={}
        for k in K:
            M=P['M'][k];rng=lottery(self.i,b,k);groups=slates(P['ok'],M,N,rng)
            meta[k]=(groups,rng.random(N),representatives(M),max(1.,(M!=M[:,:1]).any(1).sum()/N))
            prior[k]=whole((M.astype(int)-M[:,:1].astype(int)).T@P['mu'],P['sizes'][k])
            for met in METHOD:
                state[k,met]=dict(s=np.zeros(M.shape[1]),r=np.zeros(M.shape[1]),cost=[0],seen=[],H=[0],D=[0])
        log(self.f,'forecast_alone',bout=b,whole=prior)
        cache={}
        for t in range(N):
            want={};shown={}
            for key,z in state.items():
                k,met=key;groups,coins,rep,scale=meta[k];ix=groups[t];a=P['M'][k][ix];m=P['m'][ix]
                q=ask(met,a,rep,z['s'],m,t,scale,C['floor'],C['eta']);jj=draw(q,float(coins[t]));j=int(ix[jj])
                want[key]=(j,jj,float(q[jj]),ix);shown['/'.join(key)]=dict(j=j,root=P['roots'][j],prob=float(q[jj]),coin=float(coins[t]),size=len(ix),previous=z['H'][-1])
            log(self.f,'questions',ph='ask',bout=b,t=t,shown=shown)
            fresh=sorted({v[0] for v in want.values()}-cache.keys())
            for j in fresh:cache[j]=self.paired('ask',P,j)
            received={}
            for key,(j,jj,p,ix) in want.items():
                k,met=key;z=state[key];assert j not in z['seen'];z['seen'].append(j)
                u,n0,n1,z0,z1=cache[j];real,res,_=account(P['M'][k][ix],P['mu'][ix],jj,u,p)
                z['s']+=real;z['r']+=res;z['H'].append(whole(z['s'],P['sizes'][k]));z['D'].append(whole(z['r'],P['sizes'][k]))
                z['cost'].append(z['cost'][-1]+n0+n1-1)
                received['/'.join(key)]=dict(j=j,u=u,n0=n0,n1=n1,cumulative=z['cost'][-1],observed=z['H'][-1],residual=z['D'][-1])
            log(self.f,'feedback',ph='ask',bout=b,t=t,fresh=fresh,received=received)
        props={};used={}
        for (k,met),z in state.items():
            idx=cuts(z['cost']);used[k+'/'+met]=idx
            for v,name in [('H','observed'),('D','residual')]:props[k+'/'+met+'/'+name]={x:z[v][j] for x,j in idx.items()}
        for k,v in prior.items():props[k+'/prior/forecast']={x:v for x in C['cut']}
        log(self.f,'propose',bout=b,choices=props,seen=used)
        return props,len(cache)
    def run(self):
        unc=0;un=0
        for b,anchor in enumerate(C['origins']):
            H={k:rd(HIST/f'{self.i}_{b}_{k}_6.npz') for k in K};s=rd(HIST/f'{self.i}_{b}_support.npz')
            A=self.pre('ask',b,anchor,H,s);prop,count=self.investigate(b,A);un+=count
            unc+=len(A['ids'])-count;del A
            P=self.pre('confirm',b,anchor,H,s)
            log(self.f,'confirm_seal',bout=b,choices=prop);pair,u,ex=self.measure('confirm',P);unc+=ex;kept={}
            delta={}
            for k,M in P['M'].items():
                assert not np.any(M[~pair]!=M[~pair,:1]);a=M[pair].astype(int);delta[k]=(a-a[:,:1]).T@u
            for key,props in prop.items():
                s0=delta[key.split('/')[0]]
                kept[key]={w:props[w] if s0[props[w]]>0 else 0 for w in C['confirm_keys']}
            log(self.f,'retain',bout=b,choices=kept);del P
            P=self.pre('blind',b,anchor,H,s);log(self.f,'blind_seal',bout=b,proposed=prop,kept=kept)
            _,_,ex=self.measure('blind',P);unc+=ex;log(self.f,'bout_end',bout=b);del P
        cc=dict(self.cost,ask_unique_pairs=un,prefix_only_steps=unc,physical_steps=self.cost['steps']+unc)
        log(self.f,'end',cost=cc);return dict(source=self.i,cost=cc)
def work(i):
    try:
        B.setup_cpu()
        with gzip.open(EV/f'{i}.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:out=EpisodeStudy(i,f).run()
        save(EV/f'{i}.json',out);print('done',i,out['cost'],flush=True)
    except Exception:
        (EV/f'{i}_failure.txt').write_text(traceback.format_exc(),encoding='utf8');raise
def main():
    assert read(FIT/'exit.json')['complete'];EV.mkdir();st=time.monotonic();ok=False
    inp=[E/'MODEL.md',E/'contract.json',E/'common366.py',E/'arena366.py',Path(__file__),ROOT/'src/rfl_consequential_disagreement_v366/__init__.py',
        *(FIT/f'{i}.pt' for i in C['sources']),FIT/'exit.json',*HIST.glob('*_6.npz'),*HIST.glob('*_support.npz'),
        *(B.prev359.R/f'{i}_scope.pt' for i in C['sources']),*(B.prev361.R/f'{i}_prior.pt' for i in C['sources'])]
    save(EV/'start.json',dict(pins=B.pin(inp),utc=B.old.m.utc()))
    try:
        with ProcessPoolExecutor(max_workers=C['workers']) as ex:list(ex.map(work,C['sources']))
        ok=True
    finally:
        done=[i for i in C['sources'] if (EV/f'{i}.json').exists()];cc=Counter()
        for i in done:cc.update(read(EV/f'{i}.json')['cost'])
        ok=ok and len(done)==len(C['sources']) and cc['episodes']<=C['max_completed'] and cc['physical_steps']<=C['max_steps']
        save(EV/'exit.json',dict(complete=ok,done=done,cost=cc,seconds=time.monotonic()-st,utc=B.old.m.utc()))
    assert ok
if __name__=='__main__':main()
