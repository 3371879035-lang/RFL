from arena371 import *
import multiprocessing as mp
import traceback,datetime
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
D=35
REG=tuple(C[a+'_ridge'] for a in ('public','conditional','gate'))
SCHOOLS=['live','proposal'];METHOD=['never','learned','random','masked','plugin']
def put(path,z):np.savez_compressed(path,**z)
def zero(n):return np.zeros(n,bool)
class Life(DispatchStudy):
    def __init__(self,i,folder=R):
        super().__init__(i);self.root=folder/str(i);self.root.mkdir()
        self.history={k:nn.Memory(D) for k in K};self.live={k:nn.Bundle.empty(D) for k in K};self.new=self.live.copy()
        self.pub={k:self.live[k].public.copy() for k in K};self.gen={k:-1 for k in K};self.pgen=self.gen.copy()
    def snapshot(self,path):
        z={}
        for k in K:
            for lab,book in [('live',self.live),('proposal',self.new)]:
                for key,v in book[k].dump().items():z['_'.join((k,lab,key))]=v
            z[k+'_public']=self.pub[k]
        put(path,z)
    def study(self,ph,b):
        path=self.root/f'{b:03}_{ph}';path.mkdir()
        with gzip.open(path/'routes.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
            self.f=f;P=self.frame(ph,b)
            rng=np.random.default_rng(np.random.SeedSequence([C['lottery'],self.i,b,list(C['phases']).index(ph)]))
            ix=P['ix'];tickets=C['tickets']
            if ph=='practice':
                tickets=min(tickets,len(ix))
                ix=np.sort(rng.choice(ix,tickets,replace=False))
            n=len(ix);coin=rng.random(n);base=public(P,ix);base['coin']=coin
            data={k:cut(P['pred'][k],ix) for k in K}
            for k,p in data.items():
                base[k+'_x']=p['x'];base[k+'_margin']=p['margin'];base[k+'_anchor']=p['tie']
            if ph=='practice':
                # Last proposal genuinely predicts the independent practice ticket BEFORE the paid read, even if not deployed.
                beliefs={k:self.new[k].predict(**p) for k,p in data.items()}
                for k,a in beliefs.items():
                    for name in ('b','eta','G','g','m','a','a0'):base[k+'_'+name]=a[name]
                put(path/'forecast.npz',base);s=self.notice(P,ix,np.ones(n,bool))
                z={'notice':s}
                for k,a in beliefs.items():z[k+'_after']=nn.act_for(a,np.ones(n,bool),s)
                put(path/'decided.npz',z);out,cost,fixed=self.outcomes(ph,P,ix,False)
                put(path/'terminal.npz',out);metrics={}
                for k,memory in self.history.items():
                    p=data[k];sw,gain=memory.observe(p['x'],p['margin'],s,out['y'],beliefs[k]);self.new[k]=memory.proposal(REG)
                    metrics[k]=dict(switch=int(sw.sum()),positive=int((gain>0).sum()),negative=int((gain<0).sum()),total=int(memory.n.sum()),past_switches=memory.switches,counts=memory.n.tolist())
                cost['read_union']=n
            else:
                # Both ready tasks and all lotteries are public before any lookup.
                specs={};read_masks={};pred={};union=zero(n)
                for k,p in data.items():
                    anchor=p['tie'];specs[k+'_anchor']=(zero(n),anchor)
                    specs[k+'_public']=(zero(n),nn.choose(p['margin']+p['x']@self.pub[k],anchor))
                    specs[k+'_public_new']=(zero(n),nn.choose(p['margin']+p['x']@self.new[k].public,anchor))
                    for lab,theta in [('live',self.live[k]),('proposal',self.new[k])]:
                        tag=k+'_'+lab;bel=theta.predict(**p);pred[tag]=bel
                        L,Q=nn.allocate(bel['G'],coin,C['charge_ticks']/C['outcome_ticks'],C['slate'])
                        V,_=nn.allocate(bel['v'],coin,C['charge_ticks']/C['outcome_ticks'],C['slate'])
                        for m,q in zip(METHOD,[zero(n),L,Q,L,V]):
                            read_masks[tag+'_'+m]=q
                            # Never or masked uses marginal decision regardless of real observed value.
                            specs[tag+'_'+m]=(q,bel['a0'] if m in ('never','masked') else tag)
                            union|=q
                        for key in ('m','G','v','b','a','a0','avg'):base[tag+'_'+key]=bel[key]
                put(path/'forecast.npz',dict(base,**{tag+'_ask':q for tag,q in read_masks.items()}))
                s=self.notice(P,ix,union);chosen={};asks={}
                for lab,(q,spec) in specs.items():
                    chosen[lab]=nn.act_for(pred[spec],q,s) if isinstance(spec,str) else spec
                    asks[lab]=q
                put(path/'decided.npz',dict(notice=s,**chosen))
                out,cost,fixed=self.outcomes(ph,P,ix,True);put(path/'terminal.npz',out)
                metrics={};y=out['y']
                for lab,a in chosen.items():
                    k=lab.split('_')[0];ref=data[k]['tie'];d=(a.astype(int)-ref.astype(int))*y
                    pos=int((d>0).sum());neg=int((d<0).sum());nread=int(asks[lab].sum())
                    metrics[lab]=dict(better=pos,worse=neg,net=pos-neg,reads=nread,ticks=(pos-neg)*C['outcome_ticks']-nread*C['charge_ticks'])
                cost['read_union']=int(union.sum())
                if ph=='blind':
                    # The auditor only reads the remaining announcement AFTER both terminal laws / frozen actions have been sealed.
                    extra=self.notice(P,ix,~union);survey=np.where(union,s,extra)
                    put(path/'audit_only.npz',dict(notice=survey));cost['audit_only_reads']=int((~union).sum())
            self.free(P);save(path/'done.json',dict(source=self.i,wave=b,phase=ph,eligible_observed=n,physical=cost,fixed_outcomes=fixed,metrics=metrics))
        return metrics,Counter(cost)
    def train(self,b):
        co=Counter();self.snapshot(self.root/f'{b:03}_entry.npz')
        for ph in ['field','practice','trial']:
            rr,d=self.study(ph,b);co.update(d)
        self.snapshot(self.root/f'{b:03}_tested.npz')
        choices={}
        for k in K:
            lt=rr[k+'_live_learned']['ticks'];nt=rr[k+'_proposal_learned']['ticks'];pu=rr[k+'_public']['ticks'];pnew=rr[k+'_public_new']['ticks']
            old=self.gen[k];oldp=self.pgen[k]
            if nt>lt:self.live[k]=self.new[k];self.gen[k]=b
            if pnew>pu:self.pub[k]=self.new[k].public.copy();self.pgen[k]=b
            choices[k]=dict(prior=old,kept=self.gen[k],trial_delta_ticks=nt-lt,public_prior=oldp,public_kept=self.pgen[k],public_delta_ticks=pnew-pu)
        save(self.root/f'{b:03}_adopt.json',choices);return co
    def blind(self,b):
        self.snapshot(self.root/'frozen.npz');rr,d=self.study('blind',b);return d
def child(i,port):
    try:
        B.setup_cpu();s=Life(i);port.send(('ready',i))
        while True:
            ph,b=port.recv()
            if ph=='train':port.send(('trained',s.train(b)))
            else:
                assert ph=='blind';port.send(('complete',s.blind(b)));break
    except BaseException:
        t=traceback.format_exc();(R/f'{i}_failure.txt').write_text(t,encoding='utf8');port.send(('failed',t));raise
    finally:port.close()
def main():
    assert read(old.R/'exit.json')['complete'];R.mkdir();n=C['sources'];ctx=mp.get_context('spawn');workers=[];pipes=[];train=Counter();final=Counter();ok=False;b=0
    files=[E/'contract.json',E/'MODEL.md',E/'arena371.py',Path(__file__),ROOT/'src/rfl_costed_observation_v371/__init__.py',E.parent/'portable_feedback_practice_v284/dispatch.py',old.R/'exit.json',*[old.R/f"{i}_{read(old.R/'exit.json')['waves']}_final.npz" for i in n]]
    save(R/'start.json',dict(utc=utc(),pins=B.pin(files)))
    def collect(lab):
        res=[]
        for p in pipes:
            k,d=p.recv()
            if k!=lab:raise RuntimeError((k,d))
            res.append(d)
        return res
    try:
        for i in n:
            p,q=ctx.Pipe();w=ctx.Process(target=child,args=(i,q));w.start();q.close();workers.append(w);pipes.append(p)
        assert collect('ready')==n;clock=time.monotonic();save(R/'training_start.json',dict(utc=utc(),seconds=C['seconds']))
        with (R/'waves.jsonl').open('x',encoding='utf8',buffering=1) as f:
            while b<C['max_waves']:
                for p in pipes:p.send(('train',b))
                for d in collect('trained'):train.update(d)
                b+=1;tm=time.monotonic()-clock;f.write(json.dumps(dict(waves=b,seconds=tm,cost=train))+'\n')
                if tm>=C['seconds']:break
        tm=time.monotonic()-clock;save(R/'training_end.json',dict(waves=b,seconds=tm,utc=utc(),cost=train,stop='clock' if tm>=C['seconds'] else 'wave_cap'))
        for p in pipes:p.send(('blind',b))
        for d in collect('complete'):final.update(d)
        for w in workers:w.join()
        ok=all(w.exitcode==0 for w in workers)
    finally:
        if not ok:
            for w in workers:
                if w.is_alive():w.terminate()
            for w in workers:w.join()
        for p in pipes:p.close()
        save(R/'exit.json',dict(complete=ok,waves=b,utc=utc(),train=train,final=final))
    assert ok
if __name__=='__main__':main()
