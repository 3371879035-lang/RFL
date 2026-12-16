"""Condition on real policy disagreements; learn their incremental consequence by executing both policies."""
from sites390r import SiteStream
from transfer390 import E,B,K,Counter,np,json,gzip,read,save,dump,torch,Learner,pick,flatanchors,dists,features,dat,ProcessPoolExecutor,Path,argparse
from learner389 import design
from model390 import yof
from collections import defaultdict
import time,traceback
def val(v,a):
    return np.where(a<0,0.,v[np.arange(len(a)),np.maximum(a,0)])
class CasePracticeGate:
    def __init__(self):self.theta=None;self.X=[];self.y=[];self.mean=0.
    def vote(self,origin):
        f,p,b,a=origin['phi'],origin['prior'],origin['base'],origin['case'];d=p if self.theta is None else p+f@self.theta
        return d,np.where(d>0,a,b),np.where(self.mean>0,a,b)
    def observe(self,f,p,y):
        if len(y):
            self.X.append(f.copy());self.y.append(np.stack((p.copy(),y.copy()),1));D=np.concatenate(self.X);a=np.concatenate(self.y);self.theta=np.linalg.solve(4*np.eye(D.shape[1])+D.T@D,D.T@(a[:,1]-a[:,0]));self.mean=a[:,1].sum()/(4+len(a))
    def state(self):return dict(theta=None if self.theta is None else self.theta.tolist(),mean=float(self.mean),n=sum(map(len,self.y)))
class FrozenCase:
    def __init__(self,i,s):
        self.i=i;orig=E/'run1';self.params=read(E/'transfer1'/str(i)/'calibrated.json');self.md={};self.tr={};self.rec={};self.H={};self.prior=read(E.parent/'practice_revises_explanation_v389'/'run1'/str(i)/'adopt.json');cfg=read(orig/'start.json')['cfg'];f=torch.load(orig/str(i)/'frozen.pt',map_location='cpu',weights_only=False);n=read(orig/'train_end.json')['waves']
        for k in K:
            self.md[k]=Learner.from_state(f[k+'_active'],cfg);self.tr[k]=f[k+'_trust_active'];self.rec[k],self.H[k]=flatanchors(orig/str(i),k,n,self.md[k]);assert self.rec[k]==read(E/'transfer1'/str(i)/(k+'_confirmed_history.json'))
        # Prove the implementation reproduces the already issued old trial candidates without reading any old outcomes.
        O=dat(orig/str(i)/'000_trial'/'ordinary_before.npz');record=dat(E/'transfer1'/str(i)/'tryout'/'ordinary_before.npz')
        for k in K:
            t=k+'_';o=self.propose(k,O[t+'t'],O[t+'g'],O[t+'allow'],O[t+'a_inc389']);sel=record[t+'scope'];assert np.array_equal(o['base'][sel],record[t+'base']) and np.array_equal(o['case'][sel],record[t+'context']);assert np.allclose(o['w'][sel],record[t+'borrow_weight'],atol=1e-8)
    def propose(self,k,x,g,allow,inc):
        h=self.md[k].predict(x,g);v=h['v'];new=v.copy();ww=np.zeros_like(v);rec=self.rec[k];dd=dists(self.H[k],h['emb'].astype(float));coef=self.params[k]['beta'];anchors=np.full(v.shape,-1,int)
        for go in (1,2):
            for a in range(4):
                hs=[j for j in range(2*len(rec)) if rec[j//2]['a']==a and rec[j//2]['goal']==go]
                if not hs:continue
                for l in np.flatnonzero((g==go)&allow[:,a]):
                    j=hs[int(np.argmin(dd[l,hs]))];anchors[l,a]=j;w=float(np.clip(features(rec,j,l,h,dd)@coef,0,1));ww[l,a]=w;new[l,a]+=w*(rec[j//2]['y'][j%2]-v[l,a])
        raw=pick(v,allow);base=np.where(design(v,inc,raw,g)@self.tr[k]>0,raw,inc);changed=pick(new,allow);case=np.where(raw==changed,base,changed)
        va,vb,na,nb=val(v,case),val(v,base),val(new,case),val(new,base);phi=np.c_[np.ones(len(g)),g==1,case<0,base<0,base!=raw,va,vb,na,nb,na-va,nb-vb,val(ww,case),val(ww,base),*(case==a for a in range(4)),*(base==a for a in range(4))]
        return dict(base=base,case=case,raw=raw,phi=phi,prior=va-vb,w=ww,anchors=anchors)
def runsource(args):
    i,cfg,r,wire=args;B.setup_cpu();torch.set_num_threads(1);s=SiteStream(i,cfg,r);s.public_priors();F=FrozenCase(i,s);gates={k:CasePracticeGate() for k in K};total=Counter();use={};d=s.d;score=defaultdict(Counter);examples={}
    def sc(phase,k,name,acts,ys,base,by):
        c=score[phase+'/'+k+'/'+name];dt=ys-by;m=acts!=base;c.update(n=len(ys),acting=int((acts>=0).sum()),rescued=int((ys>0).sum()),harmed=int((ys<0).sum()),net=int(ys.sum()),changed=int(m.sum()),better=int((dt>0).sum()),worse=int((dt<0).sum()),dnet=int(dt.sum()))
    for ph,n in [('practice',2 if wire else 8),('trial',1),('blind',1 if wire else 2)]:
        for j in range(n):
            sites,P,counts=s.public_sites(ph,j);dd=d/f'{j:03}_{ph}';total[ph+'/screened']+=counts['screened'];Z={};allacts={};plans={};issued={};to=set()
            for u,k in enumerate(K):
                z=sites[k];g=z['g'];inc=z['acts']['checked_linked'] if F.prior[k] else z['acts']['current'];o=F.propose(k,z['t'],g,z['allow'],inc);b,a=o['base'],o['case'];diff=np.flatnonzero(a!=b);delta,learn,constant=gates[k].vote(o);actors=dict(base=b,case=a,context=learn,constant=constant)
                if ph=='blind':actors['selected']=learn if use[k] else b
                rng=np.random.default_rng(39090173+i*137+u*79+j*183+(19 if wire else 0));sel=rng.permutation(diff)[:32] if ph=='practice' else np.arange(len(b));t=k+'_'
                for nm,v in dict(eligible_roots=z['ids'],ky=z['ky'],g=g,sel=sel,delta=delta,**o,**{'used_'+nm:v for nm,v in actors.items()}).items():issued[t+nm]=np.asarray(v)
                Z[k]=o;allacts[k]=actors;plans[k]=sel;total[ph+'/'+k+'/eligible']+=len(b);total[ph+'/'+k+'/disputes']+=len(diff);total[ph+'/'+k+'/purchased_disputes']+=int((a[sel]!=b[sel]).sum())
                for l in sel:
                    key=tuple(map(int,z['ky'][l]));to.update([key+(ac,) for ac in {-1,int(b[l]),int(a[l])}])
            save(dd/'learners_before.json',{k:gt.state() for k,gt in gates.items()});dump(dd/'decisions_before.npz',issued);pool={}
            with gzip.open(dd/'native_routes.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
                for ky in sorted(to):
                    bits,tr,rc=s.factorial_route(ky[0],ky[1:]);pool[ky]=(bits,tr,rc);f.write(json.dumps([ky,bits,tr,rc],separators=(',',':'))+'\n');total[ph+'/terminal_routes']+=1;total[ph+'/terminal_steps']+=len(tr)
            Y={}
            for k in K:
                o=Z[k];z=sites[k];sel=plans[k];g=z['g'][sel];keys=[tuple(map(int,z['ky'][l])) for l in sel];keep=np.array([pool[v+(-1,)][0] for v in keys],int);t=k+'_';Y[t+'keep']=keep;ys={}
                for name,full in allacts[k].items():
                    act=full[sel];bits=[]
                    for v,ac in zip(keys,act):
                        b0,tr,rc=pool[v+(int(ac),)];ref=pool[v+(-1,)];assert tr[:3]==ref[1][:3] and tr[3][:2]==ref[1][3][:2] and rc[:3]==ref[2][:3];bits.append(b0)
                    ys[name]=yof(keep,np.asarray(bits,int),g);Y[t+name+'_bits']=np.array(bits,int);sc(ph,k,name,act,ys[name],o['base'][sel],ys['base'])
                dt=ys['case']-ys['base'];used=allacts[k]['context'][sel]!=o['base'][sel];df=o['base'][sel]!=o['case'][sel];Q=score[ph+'/'+k+'/opportunities'];Q.update(all=len(sel),disputed=int(df.sum()),effective=int((dt!=0).sum()),offered_good=int((dt>0).sum()),offered_bad=int((dt<0).sum()),assented=int((df&used).sum()),good_acted=int(np.sum((dt>0)&used)),bad_acted=int(np.sum((dt<0)&used)),kept_good=int(np.sum((dt>0)&~used)),avoided_bad=int(np.sum((dt<0)&~used)))
                if ph=='practice':gates[k].observe(o['phi'][sel],o['prior'][sel],dt)
                if ph=='trial':use[k]=bool((ys['context']-ys['base']).sum()>0)
                if ph=='blind':
                    for n1,l in enumerate(sel):
                        if dt[n1]:
                            tag=k+'/'+('used' if used[n1] else 'retained')+('/helpful' if dt[n1]>0 else '/harmful');examples.setdefault(tag,dict(source=i,panel=j,root=keys[n1][0],g=int(g[n1]),base=int(o['base'][l]),case=int(o['case'][l]),expected_delta=float(issued[t+'delta'][l]),actual=int(dt[n1]),endpoints=[int(keep[n1]),int(Y[t+'base_bits'][n1]),int(Y[t+'case_bits'][n1])]))
            dump(dd/'actual_bits.npz',Y);s.free(P)
        if ph=='practice':save(d/'frozen_gate.json',{k:v.state() for k,v in gates.items()})
        if ph=='trial':save(d/'adopt.json',use)
    obj=dict(scores=score,cost=total,adopt=use,examples=examples,gate={k:v.state() for k,v in gates.items()});save(d/'report.json',obj);return obj
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');wire=ap.parse_args().wire;cfg=read(E/'run1'/'start.json')['cfg'];cfg.update(phases=dict(practice=240,trial=360,blind=240) if wire else dict(practice=1200,trial=1800,blind=1200),starts=dict(practice=1441000000,trial=1447000000,blind=1453000000) if wire else dict(practice=1411000000,trial=1417000000,blind=1423000000));ids=[0] if wire else cfg['sources'];r=E/('action_wire1' if wire else 'action1');r.mkdir();clk=time.monotonic();ok=False;D=defaultdict(Counter);cost=Counter();ad=Counter();ex={};save(r/'start.json',dict(cfg=cfg,executed_sources=ids,pins=B.pin([Path(__file__),E/'sites390r.py',E/'ACTION_TRIAL.md',E/'arena390.py',E/'transfer390.py',E/'run1'/'train_end.json',E/'transfer1'/'exit.json'])))
    try:
        with ProcessPoolExecutor(max_workers=min(8,len(ids))) as pool:
            for a in pool.map(runsource,[(i,cfg,r,wire) for i in ids]):
                for n,v in a['scores'].items():D[n].update(v)
                cost.update(a['cost']);ad.update({k:int(v) for k,v in a['adopt'].items()})
                for n,v in a['examples'].items():ex.setdefault(n,v)
        save(r/'summary.json',dict(scores=D,adopt=ad,cost=cost,examples=ex));ok=True
    finally:save(r/'exit.json',dict(complete=ok,seconds=time.monotonic()-clk))
if __name__=='__main__':main()
