from base365b import *
class Study(Arena):
    def practice(self,b,H,P):
        K={};spent={};track={};total_unique=0
        for k in HISTORIES:
            M=P['M'][k];rng=lottery(self.i,b,k);parts=slates(P['ok'],M,N,rng)
            K[k]=dict(rep=representatives(M),parts=parts,coins=rng.random(N),
                      scale=max(1.,np.any(M!=M[:,:1],axis=1).sum()/N))
            for m in METHODS:spent[k,m]=0;track[k,m]=[(0,0)]
        scores={(k,m):np.zeros(P['M'][k].shape[1]) for k in HISTORIES for m in METHODS}
        for t in range(N):
            want={};seals={}
            for k in HISTORIES:
                M=P['M'][k];v=K[k];ix=v['parts'][t];cands=M[ix];coin=float(v['coins'][t]);seals[k]={}
                for method in METHODS:
                    sc=scores[k,method];q=probabilities(method,cands,v['rep'],sc,t,v['scale'],C['floor'],C['eta'])
                    jj=draw(q,coin);j=int(ix[jj]);want[k,method]=j,float(q[jj])
                    seals[k][method]=dict(j=j,root=P['roots'][j],q=float(q[jj]),prior=whole(sc,P['sizes'][k]),coin=coin)
            log(self.f,'questions',ph='ask',bout=b,round=t,choices=seals)
            receipt={j:self.paired('ask',P,j) for j in sorted({j for j,q in want.values()})};total_unique+=len(receipt)
            after={}
            for (k,m),(j,q) in want.items():
                u,n0,n1,_,_=receipt[j];spent[k,m]+=n0-1+n1
                sc=scores[k,m];update(sc,P['M'][k][j],u,q);w=whole(sc,P['sizes'][k]);track[k,m].append((spent[k,m],w))
                after[k+'/'+m]=dict(received=P['roots'][j],u=u,cumulative_extra_steps=spent[k,m],provisional=w)
            log(self.f,'feedback',ph='ask',bout=b,round=t,seen=after)
        proposed={};stages={}
        for (k,m),tr in track.items():
            key=k+'/'+m
            stages[key]={**{'n'+str(n):n for n in C['check_counts']},
                         **{'s'+str(cap):max(j for j,(cost,_) in enumerate(tr) if cost<=cap) for cap in C['extra_step_budgets']}}
            proposed[key]={snap:tr[j][1] for snap,j in stages[key].items()}
        log(self.f,'propose',bout=b,chosen=proposed,number_seen=stages)
        return proposed,total_unique
    def run(self):
        un=0
        for b,t in enumerate(C['origins']):
            H={k:rd(HIST/f'{self.i}_{b}_{k}_6.npz') for k in HISTORIES};s=rd(HIST/f'{self.i}_{b}_support.npz')
            P=self.pre('ask',b,t,H,s);proposed,n=self.practice(b,H,P);un+=n;del P
            P=self.pre('confirm',b,t,H,s)
            log(self.f,'confirm_seal',bout=b,choices=proposed,keys=C['confirm_keys'])
            d=self.read_panel('confirm',P);kept={}
            for key,choice in proposed.items():
                M=P['M'][key.split('/')[0]].astype(int);gain=(M-M[:,:1]).T@d['u']
                kept[key]={when:(choice[when] if gain[choice[when]]>0 else 0) for when in C['confirm_keys']}
            log(self.f,'retain',bout=b,kept=kept);del P,d
            P=self.pre('blind',b,t,H,s);log(self.f,'blind_seal',bout=b,proposed=proposed,kept=kept)
            self.read_panel('blind',P);log(self.f,'close_bout',bout=b);del P
        screen=C['per_bout']['ask']*len(C['origins']);c=dict(self.cost)
        c.update(ask_prefixes=screen,unique_paired_ask=un,physical_steps_including_screen=c['steps']+screen-un)
        log(self.f,'end',cost=c);return dict(source=self.i,cost=c)
def work(i):
    try:
        B.setup_cpu()
        with gzip.open(EV/f'{i}.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:r=Study(i,f).run()
        save(EV/f'{i}.json',r);print('done',i,r['cost'],flush=True)
    except Exception:
        (EV/f'{i}_failure.txt').write_text(traceback.format_exc(),encoding='utf8');raise
def main():
    assert read(HIST/'exit.json')['complete'];EV.mkdir();st=time.monotonic();ok=False
    files=[E/'contract.json',E/'MODEL.md',E/'base365b.py',E/'repair.md',Path(__file__),ROOT/'src/rfl_disagreement_practice_v365/__init__.py',
        HIST/'exit.json',*sorted(HIST.glob('*_6.npz')),*sorted(HIST.glob('*_support.npz')),
        *(B.prev359.R/f'{i}_scope.pt' for i in C['sources']),*(B.prev361.R/f'{i}_prior.pt' for i in C['sources'])]
    save(EV/'start.json',dict(utc=B.old.m.utc(),pins=B.pin(files)))
    try:
        with ProcessPoolExecutor(max_workers=C['workers']) as ex:list(ex.map(work,C['sources']))
        ok=True
    finally:
        done=[i for i in C['sources'] if (EV/f'{i}.json').exists()];cost=Counter()
        for i in done:cost.update(read(EV/f'{i}.json')['cost'])
        ok=ok and len(done)==len(C['sources']) and cost['episodes']<=C['max_completed_episodes'] and cost['physical_steps_including_screen']<=C['max_physical_steps']
        save(EV/'exit.json',dict(complete=ok,done=done,cost=cost,seconds=time.monotonic()-st,utc=B.old.m.utc()))
    assert ok
if __name__=='__main__':main()
