from pathlib import Path
import os,sys,json,gzip
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
E4=Path(__file__).resolve().parent;P3=E4.parent/'test_abstention_v373';sys.path.insert(0,str(P3))
from run373 import DispatchStudy,data,public,nn,alg,B,rd,read,save,utc,np,E371,E372
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
C=read(E4/'contract.json');R=E4/'run1';K=C['histories'];roles=('whole','loc')
def build(old,new):
    q=np.stack([old[0],new[0]])
    # Candidate index encodes reading gate, free action, after-reading action, respectively.
    t=np.stack([np.where(q[j>>2,:,None],(old,new)[j&1][2],(old,new)[(j>>1)&1][1][:,None]) for j in range(8)])
    return q,t
def propose(score,allowed,current):
    m=max(score[j] for j in allowed)
    ix=[j for j in allowed if abs(score[j]-m)<1e-8]
    return min(ix,key=lambda j:((j^current).bit_count(),j))
def choose(p,i):return np.sort(p.choice(i,min(C['practice_limit'],len(i)),replace=False))
def realize(tab,indices,s):
    a=tab[:,indices,0].astype(int).copy()
    has=s[indices]>=3
    if has.any():
        pick=indices[has];a[:,has]=tab[:,pick,s[pick]-3]
    return a
class Study(DispatchStudy):
    def __init__(self,i):
        super().__init__(i,C);self.dir=R/str(i);self.dir.mkdir()
        ff=rd(E371/'run1'/str(i)/'frozen.npz');f=rd(P3/'run1'/str(i)/'frozen.npz');beta=read(E372/'run2'/str(i)/'frozen.json')
        self.b={k:nn.Bundle(**{a:ff[k+'_live_'+a] for a in ('public','each','freq','gate')}) for k in K}
        self.beta={k:np.asarray(beta[k+'_active']) for k in K}
        self.rf={k:tuple(f[k+'_reply_live_'+a] for a in ('response','gate')) for k in K}
        self.live={k:{a:0 for a in roles} for k in K};self.acc={k:np.zeros(8) for k in K}
    def block(self,ph,j,props=None):
        folder=self.dir/f'{j:02}_{ph}';folder.mkdir();audit={};masks={};tabs={};picks={};plans={};knows={};stats={}
        with gzip.open(folder/'routes.jsonl.gz','xt',encoding='utf-8',compresslevel=1) as out:
            self.f=out;P=self.frame(ph,j);ix=P['ix'];n=len(ix);pub=public(P,ix);allidx=np.arange(n);union=np.zeros(n,bool);visited=np.zeros(n,bool)
            rng=np.random.default_rng(np.random.SeedSequence([C['lottery'],self.i,j,list(C['phases']).index(ph)]))
            coin=rng.random(n);pub['coin']=coin
            for k in K:
                z,m0,bel,tie=data(P['pred'][k],ix,self.b[k],self.beta[k]);rep=alg.reply(z,bel,m0,tie,self.b[k].freq,self.rf[k])
                f0=alg.plan(bel['b']*m0,coin,C['price'],C['slate']);f1=alg.plan(rep['value'],coin,C['price'],C['slate'])
                q,t=build((f0,bel['a0'],bel['a']),(f1,rep['a0'],rep['a']))
                pub[k+'_gates']=q;pub[k+'_tables']=t;tabs[k]=t;masks[k]=q
                if ph=='practice':
                    d=np.flatnonzero((t!=t[0]).any(axis=(0,2)));sel=choose(rng,d);picks[k]=sel;visited[sel]=True
                    mult=len(d)/len(sel) if len(sel) else 0;knows[k]=mult;pub[k+'_paid_cases']=sel
                    union[sel]|=np.any(q[:,sel],axis=0);stats[k]=dict(possible=len(d),sampled=len(sel),notices=int(np.any(q[:,sel],axis=0).sum()),inclusion=1/mult if mult else None)
                else:
                    plan={'old':0,'full':7,**self.live[k]}
                    if ph=='trial':plan.update({a+'_proposal':val for a,val in props[k].items()})
                    plans[k]=plan
                    for num in plan.values():union|=q[num>>2]
            if ph!='practice':visited[:]=True
            pub['union_query']=union;pub['union_pair']=visited;np.savez_compressed(folder/'before.npz',**pub)
            if ph!='practice':save(folder/'proposals_sealed.json',plans)
            s=self.notice(P,ix,union);actions={'notice':s}
            for k in K:
                if ph=='practice':
                    sel=picks[k];missing=sel[s[sel]<0]
                    assert not masks[k][:,missing].any() and np.all(tabs[k][:,missing,:]==tabs[k][:,missing,:1])
                    actions[k]=realize(tabs[k],sel,s)
                else:
                    for lab,num in plans[k].items():
                        q=masks[k][num>>2];assert not (q&(s<3)).any()
                        actions[k+'_'+lab]=realize(tabs[k][num:num+1],allidx,s)[0]
            np.savez_compressed(folder/'actions.npz',**actions)
            ev=np.flatnonzero(visited);raw,cost,_=self.outcomes(ph,P,ix[ev],ph!='practice')
            np.savez_compressed(folder/'raw.npz',rows=ev,**raw);y=np.zeros(n,int);y[ev]=raw['y'];cost['physical_reads']=int(union.sum())
            for k in K:
                q=masks[k];costof=q.sum(axis=1)
                if ph=='practice':
                    act=actions[k];sel=picks[k]
                    gain=((act-act[:1])@y[sel]).astype(int)
                    dt=40*knows[k]*gain-(costof[np.arange(8)>>2]-costof[0]);self.acc[k]+=dt
                    stats[k].update(positive_own_route=int((y[sel]>0).sum()),negative_own_route=int((y[sel]<0).sum()),no_target_difference=int((y[sel]==0).sum()),observed_signed_advantage=gain.tolist(),cumulative_ticks=self.acc[k].tolist(),extra_cost_re_old=(costof[np.arange(8)>>2]-costof[0]).tolist())
                else:
                    base=actions[k+'_old'];stats[k]={}
                    for lab,num in plans[k].items():
                        d=(actions[k+'_'+lab]-base)*y;reads=int(costof[num>>2]);fixed=int((d>0).sum());hurt=int((d<0).sum())
                        stats[k][lab]=dict(bundle=num,fixed=fixed,harmed=hurt,reads=reads,ticks=40*(fixed-hurt)-(reads-int(costof[0])))
            save(folder/'done.json',dict(phase=ph,source=self.i,index=j,stats=stats,physical=cost))
            self.free(P)
        return stats,Counter(cost)
    def run(self):
        train=Counter();held=Counter();log=[]
        for j in range(C['waves']):
            pre={k:dict(v) for k,v in self.live.items()}
            _,p=self.block('practice',j);train.update(p)
            props={k:{a:propose(self.acc[k],(0,7) if a=='whole' else range(8),self.live[k][a]) for a in roles} for k in K}
            test,p=self.block('trial',j,props);train.update(p)
            for k in K:
                for a in roles:
                    if test[k][a+'_proposal']['ticks']>test[k][a]['ticks']:self.live[k][a]=props[k][a]
            rec=dict(wave=j,before=pre,proposed=props,after={k:dict(v) for k,v in self.live.items()})
            save(self.dir/f'{j:02}_decision.json',rec);log.append(rec)
        save(self.dir/'frozen.json',self.live)
        for j in range(C['blind_panels']):
            _,p=self.block('blind',j);held.update(p)
        return dict(source=self.i,frozen=self.live,training=train,blind=held)
def worker(i):
    B.setup_cpu();return Study(i).run()
def main():
    R.mkdir();save(R/'start.json',dict(utc=utc(),pins=B.pin([E4/'contract.json',E4/'MODEL.md',Path(__file__),P3/'run1/exit.json',*[P3/'run1'/str(i)/'frozen.npz' for i in C['sources']]])))
    with ProcessPoolExecutor(max_workers=8) as ex:rows=list(ex.map(worker,C['sources']))
    save(R/'exit.json',dict(complete=True,utc=utc(),sources=rows,training=sum((Counter(d['training']) for d in rows),Counter()),blind=sum((Counter(d['blind']) for d in rows),Counter())))
if __name__=='__main__':main()
