from arena367 import *
def draws(P,k,r):
    M=P['M'][k];n=C['discovery_questions'];boxes=slates(P['ok'],M,n,r);coins=r.random(n);out=[]
    for ix,coin in zip(boxes,coins):
        d=(M[ix]!=M[ix,:1]).any(1);q=np.full(len(ix),1./len(ix))
        if d.any():q=(1-C['discovery_mix'])*q+C['discovery_mix']*(d/d.sum())
        z=draw(q,float(coin));out.append([int(ix[z]),float(q[z]),len(ix)])
    return out
def design(P,k,I,M,r):
    perm=r.permutation(np.flatnonzero(P['ok']));wide=((P['M'][k]!=M[:,[0]]).any(1)|(M!=M[:,[0]]).any(1))
    # G, archive and forecast are in the historic catalogue; all-dispute does not add Z.
    union=perm[wide[perm]];out={};dcount={}
    for ci,name in enumerate(N,4):
        direct=perm[M[perm,ci]!=M[perm,0]];size=min(C['duel_max'],len(direct));dcount[name]=len(direct)
        out[name]={a:[int(j) for j in v] for a,v in dict(direct=direct[:size],wide=union[:size],random=perm[:size],wide_full=union[:C['duel_max']] if size else []).items()}
    return out,dcount
class Study(Arena):
    def observe(self,ph,P,selected):
        return {j:self.paired(ph,P,j) for j in sorted(set(selected))}
    def ordinary(self,ph,b,anchor,H,s,W):
        P=self.frame(ph,b,anchor,H,s);M=collective(P,W)
        log(self.f,'ordinary_seal',ph=ph,bout=b)
        paired,u,abandoned=self.measure(ph,dict(P,M=M));self.ab+=abandoned
        gains=score(M,paired,u);log(self.f,'ordinary_result',ph=ph,bout=b,gains=gains)
        self.free(P);return gains
    def bout(self,b,anchor):
        H={k:rd(HIST/f'{self.i}_{b}_{k}_6.npz') for k in K};s=rd(HIST/f'{self.i}_{b}_support.npz')
        A=self.frame('discover',b,anchor,H,s);arrs={k:Wset(st) for k,st in H.items()}
        def forecast(k):
            M=A['M'][k].astype(int);return whole((M-M[:,[0]]).T@A['mu'],A['sizes'][k])
        trio={k:[self.arc[b,k],0,forecast(k)] for k in K};log(self.f,'qualify',bout=b,trio=trio)
        renew=self.ordinary('renew',b,anchor,H,s,{k:arrs[k][ids] for k,ids in trio.items()})
        I={k:trio[k][int(np.argmax(renew[k]))] for k in K}
        log(self.f,'incumbent',bout=b,I=I)
        ask={k:draws(A,k,rng(self.i,b,k,'discover')) for k in K}
        log(self.f,'discovery_seal',bout=b,ask=ask)
        cache=self.observe('discover',A,[v[0] for vs in ask.values() for v in vs]);self.ab+=len(A['ids'])-len(cache);self.unique['discover']+=len(cache)
        W={};stats={};cats={}
        for k,rows in ask.items():
            j=np.array([v[0] for v in rows]);q=np.array([v[1] for v in rows]);w=1/(q*np.array([v[2] for v in rows]));u=np.array([cache[ii][0] for ii in j])
            h,l,orig,goal=[A[key][j] for key in ('h','l','orig','goal')];wi=arrs[k][I[k]]
            cat=nn.catalog(A['M'][k],I[k],j,u,q,A['sizes'][k]);cats[k]=cat
            W[k]=[wi,arrs[k][0],arrs[k][trio[k][0]],arrs[k][trio[k][2]]];stats[k]={}
            for name in N:
                if name=='catalog36':W[k].append(arrs[k][cat]);continue
                n=18 if name=='fit18' else 36;labels=nn.misbind(orig,goal,u) if name=='sham36' else u
                a,z=nn.fit(h[:n],l[:n],wi,orig[:n],labels[:n],w[:n],C['ridge'])
                z.update(n=n,nonzero=int(np.count_nonzero(labels[:n])),different_binding=int((labels[:n]!=u[:n]).sum()))
                stats[k][name]=z;W[k].append(a)
        self.free(A);del A
        np.savez(R/f'{self.i}_{b}_weights.npz',**{k:np.asarray(v) for k,v in W.items()})
        log(self.f,'freeze',bout=b,cat=cats,stats=stats)
        D=self.frame('duel',b,anchor,H,s);M=collective(D,W);seq={};ds={}
        for k in K:seq[k],ds[k]=design(D,k,I[k],M[k],rng(self.i,b,k,'duel'))
        log(self.f,'duel_seal',bout=b,plan=seq,census=ds)
        cache=self.observe('duel',D,[j for v in seq.values() for z in v.values() for a in z.values() for j in a])
        self.ab+=len(D['ids'])-len(cache);self.unique['duel']+=len(cache);res={}
        for k,v in seq.items():
            res[k]={}
            for ci,(name,methods) in enumerate(v.items(),4):
                diff=M[k][:,ci].astype(int)-M[k][:,0];res[k][name]={}
                for method,order in methods.items():
                    caps={n:n if method=='wide_full' else min(n,ds[k][name]) for n in C['read_at']}
                    res[k][name][method]=nn.checks(order,cache,diff,caps,C['duel_steps'])
        self.free(D);del D;log(self.f,'votes',bout=b,results=res)
        cf=self.ordinary('confirm',b,anchor,H,s,W)
        gate={k:{name:dict(ordinary=int(cf[k][ci]>0),againstG=int(cf[k][ci]>cf[k][1])) for ci,name in enumerate(N,4)} for k in K}
        log(self.f,'adopt',bout=b,gate=gate,rule='duel uses frozen votes; combined also requires ordinary; all ties retain I')
        self.ordinary('blind',b,anchor,H,s,W);log(self.f,'bout_end',bout=b)
    def run(self):
        self.ab=0;self.unique=Counter();self.arc=archives(self.i)
        for b,t in enumerate(C['origins']):self.bout(b,t)
        cc=dict(self.cost,prefix_only_steps=self.ab,physical_steps=self.cost['steps']+self.ab,discovery_pairs=self.unique['discover'],duel_pairs=self.unique['duel'])
        log(self.f,'end',cost=cc);return cc
def work(i):
    try:
        B.setup_cpu()
        with gzip.open(R/f'{i}.jsonl.gz','xt',encoding='utf8',compresslevel=1) as stream:cc=Study(i,stream).run()
        save(R/f'{i}.json',cc);print('finished',i,cc,flush=True)
    except Exception:
        (R/f'{i}_failure.txt').write_text(traceback.format_exc(),encoding='utf8');raise
def main():
    R.mkdir();start=time.monotonic();ok=False
    inp=[AB,E/'contract.json',E/'MODEL.md',E/'arena367.py',Path(__file__),ROOT/'src/rfl_contestable_incumbent_v367/__init__.py',p.E/'arena366.py',p.FIT/'exit.json',*(p.FIT/f'{i}.pt' for i in C['sources']),*HIST.glob('*_6.npz'),*HIST.glob('*_support.npz')]
    save(R/'start.json',dict(utc=B.old.m.utc(),pins=B.pin(inp)))
    try:
        with ProcessPoolExecutor(max_workers=C['workers']) as ex:list(ex.map(work,C['sources']))
        ok=True
    finally:
        done=[i for i in C['sources'] if (R/f'{i}.json').exists()];cc=Counter()
        for i in done:cc.update(read(R/f'{i}.json'))
        ok=ok and len(done)==len(C['sources']) and cc['episodes']<=C['max_finished'] and cc['physical_steps']<=C['max_steps']
        save(R/'exit.json',dict(complete=ok,done=done,cost=cc,seconds=time.monotonic()-start,utc=B.old.m.utc()))
    assert ok
if __name__=='__main__':main()
