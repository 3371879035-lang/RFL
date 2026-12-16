from arena372 import *
from concurrent.futures import ProcessPoolExecutor
import datetime,traceback
PRE=E.parent/'costed_dispatch_observation_v371b'
AR=('active','uniform')
R=E/"run2"
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def score(q,d):
    return dict(reads=int(q.sum()),fixed=int((d[q]>0).sum()),spoiled=int((d[q]<0).sum()),net=int(d[q].sum()),ticks=int(C['outcome_ticks']*d[q].sum()-q.sum()))
def maps(B0,d):
    return B0['b']*np.clip(d,-1,1)
def mask(v,c):return nn.allocate(v,c,C['price'],C['slate'])[0]
def buy(q,cov,other):
    # Keep all chosen questions plus one independent exploratory question on every nonempty slate.
    active=q.copy();uniform=np.zeros(len(q),bool)
    for st in range(0,len(q),C['slate']):
        sl=slice(st,st+C['slate']);free=np.flatnonzero(~q[sl])
        if len(free):active[st+free[np.argmin(cov[sl][free])]]=True
        uniform[st+np.argsort(other[sl],kind='stable')[:int(active[sl].sum())]]=True
    return active,uniform
class Run(DispatchStudy):
    def __init__(self,i):
        super().__init__(i);self.root=R/str(i);self.root.mkdir()
        fp=rd(PRE/'run1'/str(i)/'frozen.npz')
        self.core={k:nn.Bundle(**{n:fp[k+'_live_'+n] for n in ('public','each','gate','freq')}) for k in K}
        self.acc={(k,a):(np.zeros((2,2)),np.zeros(2)) for k in K for a in AR}
        self.live={kk:np.zeros(2) for kk in self.acc};self.candidate_fit={kk:np.zeros(2) for kk in self.acc}
    def block(self,ph,b):
        folder=self.root/f'{b:02}_{ph}';folder.mkdir()
        with gzip.open(folder/'routes.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
            self.f=f;P=self.frame(ph,b);ix=P['ix'];n=len(ix)
            gen=np.random.default_rng(np.random.SeedSequence([C['lottery'],self.i,b,list(C['phases']).index(ph)]));coin,cov,rand=gen.random((3,n))
            base=public(P,ix);base.update(coin=coin,cover_coin=cov,uniform_coin=rand)
            union=np.zeros(n,bool);bo={};cc={};ms={};gg={};train=ph=='practice'
            for k in K:
                bo[k]=bel=self.core[k].predict(**cut(P['pred'][k],ix));c=np.divide(bel['G'],bel['b'],out=np.zeros(n),where=bel['b']>0);cc[k]=x=np.column_stack((np.ones(n),c))
                base.update({k+'_conditional':c,k+'_b':bel['b'],k+'_a':bel['a'],k+'_a0':bel['a0']})
                gate={'inherited':bel['G']}
                for a in AR:
                    gate[a]=maps(bel,c+x@self.live[k,a]);gate[a+'_new']=maps(bel,c+x@self.candidate_fit[k,a])
                gg[k]=gate
                if train:
                    real=mask(gate['active'],coin);act,un=buy(real,cov,rand);ms[k]={'active':act,'uniform':un};base[k+'_intended']=real
                else:
                    ms[k]={'never':np.zeros(n,bool)}
                    for a,v in gate.items():
                        q,matched=nn.allocate(v,coin,C['price'],C['slate']);ms[k][a]=q
                        if a in AR:ms[k][a+'_random_deploy']=matched
                for a,q in ms[k].items():base[k+'_'+a+'_ask']=q;union|=q
                for a,v in gate.items():base[k+'_'+a+'_value']=v
            np.savez_compressed(folder/'forecast.npz',**base)
            s=self.notice(P,ix,union);act={k+'_'+a:nn.act_for(bo[k],q,s) for k in K for a,q in ms[k].items()}
            np.savez_compressed(folder/'decided.npz',notice=s,**act)
            queried=np.flatnonzero(union) if train else np.arange(n)
            out,cost,fixed=self.outcomes(ph,P,ix[queried],not train)
            np.savez_compressed(folder/'terminal.npz',rows=queried,**out)
            y=np.zeros(n,int);y[queried]=out['y'];rr={}
            for k in K:
                for a,q in ms[k].items():
                    switched=q&(act[k+'_'+a]!=bo[k]['a0']);d=(act[k+'_'+a].astype(int)-bo[k]['a0'].astype(int))*y
                    v=gg[k].get(a,gg[k]['active']*0)
                    rr[k+'_'+a]=dict(**score(q,d),switched=int(switched.sum()),expectation=float(v[q].sum()),expected_switches=float(bo[k]['b'][q].sum()))
                    if train:
                        x=cc[k][switched];g,r=self.acc[k,a];g+=x.T@x;r+=x.T@(d[switched]-x[:,1])
                        self.candidate_fit[k,a]=np.linalg.solve(C['regularization']*np.eye(2)+g,r)
                        rr[k+'_'+a].update(proposed=self.candidate_fit[k,a].tolist(),cumulative_switches=int(g[0,0]))
            if ph=='blind':
                notice=np.where(union,s,self.notice(P,ix,~union))
                np.savez_compressed(folder/'audit_only.npz',notice=notice);cost['audit_only_reads']=int((~union).sum())
            cost['actual_reads_union']=int(union.sum());self.free(P);save(folder/'done.json',dict(physical=cost,metrics=rr,eligible=n,fixed=fixed))
        return rr,Counter(cost)
    def run(self):
        costs=Counter()
        for b in range(C['waves']):
            for ph in ('field','practice','trial'):
                res,c=self.block(ph,b);costs.update(c)
            choice={}
            for (k,a),oldw in self.live.items():
                d=res[k+'_'+a+'_new']['ticks']-res[k+'_'+a]['ticks'];prev=oldw.copy()
                if d>0:self.live[k,a]=self.candidate_fit[k,a].copy()
                choice[k+'_'+a]=dict(delta=d,prior=prev.tolist(),proposed=self.candidate_fit[k,a].tolist(),kept=self.live[k,a].tolist())
            save(self.root/f'{b:02}_adopt.json',choice)
        save(self.root/'frozen.json',{k+'_'+a:w.tolist() for (k,a),w in self.live.items()});rr,fin=self.block('blind',C['waves'])
        return costs,fin
def one(i):
    try:
        B.setup_cpu();return Run(i).run()
    except BaseException:
        (R/f'{i}_failure.txt').write_text(traceback.format_exc(),encoding='utf8');raise
def main():
    assert read(PRE/'run1/report/summary.json')['complete'];R.mkdir()
    paths=[E/'contract.json',E/'MODEL.md',E/'arena372.py',Path(__file__),ROOT/'src/rfl_costed_observation_v371/__init__.py',PRE/'run1/exit.json',*[PRE/'run1'/str(i)/'frozen.npz' for i in C['sources']]]
    save(R/'start.json',dict(utc=utc(),pins=B.pin(paths)));clock=time.monotonic();co=Counter();fin=Counter();ok=False
    try:
        with ProcessPoolExecutor(max_workers=len(C['sources'])) as pool:
            for a,b in pool.map(one,C['sources']):co.update(a);fin.update(b)
        ok=True
    finally:save(R/'exit.json',dict(complete=ok,utc=utc(),train=co,blind=fin,wall_including_init_and_blind=time.monotonic()-clock))
if __name__=='__main__':main()
