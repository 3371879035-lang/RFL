from arena373 import *
import rfl_test_abstention_v373 as alg
import multiprocessing as mp,traceback,datetime
E371=E.parent/'costed_dispatch_observation_v371b';E372=E.parent/'onpolicy_query_credit_v372'
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def data(p,ix,model,w):
    a=cut(p,ix);base=model.predict(**a)
    c=np.divide(base['G'],base['b'],out=np.zeros(len(ix)),where=base['b']>0)
    m0=np.clip(c+w[0]+w[1]*c,-1,1)
    z=np.column_stack((np.ones(len(ix)),m0,a['x'][:,1:33],a['x'][:,-1]))
    return z,m0,base,a['tie']
def write_np(p,ds):np.savez_compressed(p,**ds)
class Life(DispatchStudy):
    def __init__(self,i,run,cfg):
        super().__init__(i,cfg);self.root=run/str(i);self.root.mkdir();self.ar=cfg['methods']
        ff=rd(E371/'run1'/str(i)/'frozen.npz');origin=E372/'run2'/str(i);inc=read(origin/'frozen.json')
        files=sorted(origin.glob('*_practice/done.json'));counts=[read(p)['metrics'] for p in files];d=35
        self.back={k:nn.Bundle(**{a:ff[k+'_live_'+a] for a in ('public','each','freq','gate')}) for k in K}
        self.beta={k:np.array(inc[k+'_active']) for k in K};self.mm={};self.wide={};self.small={};self.rm={};self.rlive={};self.rnew={}
        for k in K:
            info=[z[k+'_active'] for z in counts];n=sum(z['switched'] for z in info);nz=sum(z['fixed']+z['spoiled'] for z in info)
            for arm in self.ar:
                self.mm[k,arm]=alg.RevisableGate(d,cfg['ridge'],n,nz);self.wide[k,arm]=np.zeros(d);self.small[k,arm]=np.zeros(2)
            self.rm[k]=alg.ReplyMemory(d,cfg['ridge'],cfg['reply_ridge']);self.rlive[k]=self.rm[k].initial();self.rnew[k]=self.rm[k].initial()
        self.snapshot(self.root/'initial.npz')
    def snapshot(self,path):
        v={}
        for (k,a),m in self.mm.items():
            p=k+'_'+a+'_';v.update({p+'live':self.wide[k,a],p+'global':self.small[k,a],p+'new':m.w,p+'newglobal':m.global_w(),p+'A':m.A,p+'r':m.r,p+'counts':np.array([m.seen,m.nz,m.old_n,m.old_nz])})
        for k in K:
            for tag,par in [('live',self.rlive[k]),('new',self.rnew[k])]:
                v[k+'_reply_'+tag+'_response'],v[k+'_reply_'+tag+'_gate']=par
        write_np(path,v)
    def block(self,ph,w,j):
        cfg=self.cfg;sl=cfg['slate'];price=cfg['price'];practice=ph=='practice';target=self.root/f'{w:03}_{ph}_{j}';target.mkdir()
        seq=j if ph=='blind' else w*cfg['practice_panels']+j if practice else w
        with gzip.open(target/'routes.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
            self.f=f;P=self.frame(ph,seq);ix=P['ix'];n=len(ix);positions=np.arange(n);none=np.zeros(n,bool)
            rg=np.random.default_rng(np.random.SeedSequence([cfg['lottery'],self.i,seq,list(cfg['phases']).index(ph)]));coin,coverage,lot=rg.random((3,n))
            public0=public(P,ix);public0.update(coin=coin,coverage=coverage,lottery=lot);lanes={};base={};masks={};specs={};union=none.copy();shadow_reply={};stamps={}
            for k in K:
                z,m0,bel,tie=data(P['pred'][k],ix,self.back[k],self.beta[k]);b=bel['b'];base[k]=z,m0,bel,tie
                q0=alg.plan(b*m0,coin,price,sl);prefix=k+'_'
                public0.update({prefix+'z':z,prefix+'m0':m0,prefix+'b':b,prefix+'a0':bel['a0'],prefix+'a':bel['a'],prefix+'value_by_notice':bel['m'],prefix+'inherit_ask':q0})
                common=alg.common(q0,coverage,sl)
                pol={a:alg.plan(alg.gate(z,m0,b,self.wide[k,a]),coin,price,sl) for a in self.ar}
                rep=alg.reply(z,bel,m0,tie,self.back[k].freq,self.rnew[k]);shadow_reply[k]=rep
                if practice:
                    extra,v,vr,nav=alg.tickets(z,m0,b,common,pol,self.mm[k,'test'],lot,price,sl)
                    public0.update({prefix+'common':common,prefix+'test_value':v,prefix+'test_variance':vr})
                    lanes[k]={a:common|(extra[a] if a!='common' else none) for a in self.ar}
                    for a in self.ar:
                        masks[k,a]=lanes[k][a];specs[k,a]=(bel['a0'],bel['a'])
                        public0[prefix+a+'_declines']=~pol[a];public0[prefix+a+'_added']=extra.get(a,none)
                    stamps[k]=dict(extra_opportunities=nav)
                    public0.update({prefix+'reply_a0':rep['a0'],prefix+'reply_a':rep['a'],prefix+'reply_prior':rep['prior']})
                else:
                    def mount(name,q,bo):
                        masks[k,name]=q;specs[k,name]=bo['a0'],bo['a']
                    mount('never',none,bel);mount('inherited',q0,bel)
                    for a in self.ar:
                        m=self.mm[k,a]
                        for lab,par in [('live',self.wide[k,a]),('global',self.small[k,a]),('new',m.w),('newglobal',m.global_w())]:
                            g=alg.gate(z,m0,b,par);mount(a+'_'+lab,alg.plan(g,coin,price,sl),bel)
                            if lab=='live':
                                public0[prefix+a+'_pred']=g
                                mount(a+'_yoked',alg.matched(pol[a],lot,sl),bel)
                    rb=alg.reply(z,bel,m0,tie,self.back[k].freq,self.rlive[k])
                    for lab,rr in [('live',rb),('new',rep)]:
                        mount('reply_'+lab,alg.plan(rr['value'],coin,price,sl),rr);mount('reply_'+lab+'_never',none,rr)
                        public0.update({prefix+'reply_'+lab+'_a':rr['a'],prefix+'reply_'+lab+'_a0':rr['a0'],prefix+'reply_'+lab+'_pred':rr['value']})
            for (k,a),m in masks.items():union|=m;public0[k+'_'+a+'_ask']=m
            write_np(target/'before.npz',public0)
            s=self.notice(P,ix,union);moves={k+'_'+a:alg.act(*specs[k,a],q,s) for (k,a),q in masks.items()}
            if practice:
                for k in K:moves[k+'_reply']=alg.act(shadow_reply[k]['a0'],shadow_reply[k]['a'],masks[k,'test'],s)
            write_np(target/'actions.npz',dict(notice=s,**moves))
            evaluated=np.flatnonzero(union) if practice else positions
            out,cost,fixed=self.outcomes(ph,P,ix[evaluated],not practice)
            write_np(target/'raw.npz',dict(rows=evaluated,**out));y=np.zeros(n,int);y[evaluated]=out['y'];results={}
            for (k,a),ask in masks.items():
                z,m0,bel,tie=base[k];act=moves[k+'_'+a];delta=(act.astype(int)-bel['a0'].astype(int))*y
                if practice:
                    sel=ask&(act!=bel['a0']);mem=self.mm[k,a];mem.learn(z,m0,sel,delta)
                    add=public0[k+'_'+a+'_added'];results[k+'_'+a]=dict(paid=int(ask.sum()),extra=int(add.sum()),extra_switch=int((sel&add).sum()),extra_pos=int(((delta>0)&add).sum()),extra_neg=int(((delta<0)&add).sum()),total_switch=mem.seen)
                else:
                    results[k+'_'+a]=dict(reads=int(ask.sum()),gross=int(delta.sum()),ticks=int(40*delta.sum()-ask.sum()))
            if practice:
                for k in K:
                    z,m0,bel,_=base[k];ask=masks[k,'test'];ss=s[ask]-3;rep=shadow_reply[k];after=moves[k+'_reply'][ask];a0=rep['a0'][ask]
                    self.rm[k].observe(z[ask],bel['m'][ask],ss,y[ask],after!=a0,(after.astype(int)-a0.astype(int))*y[ask],rep['prior'][ask])
                    self.rnew[k]=self.rm[k].proposal()
            if ph=='blind':
                full=np.where(union,s,self.notice(P,ix,~union));write_np(target/'audit_only.npz',dict(notice=full));cost['audit_reads']=int((~union).sum())
            cost['physical_reads']=int(union.sum());self.free(P)
            save(target/'done.json',dict(source=self.i,wave=w,phase=ph,panel=j,eligible=n,metrics=results,selection=stamps,physical=cost,fixed=fixed))
        return results,Counter(cost)
    def wave(self,w):
        self.snapshot(self.root/f'{w:03}_entry.npz');co=Counter()
        _,d=self.block('field',w,0);co.update(d)
        for j in range(self.cfg['practice_panels']):
            _,d=self.block('practice',w,j);co.update(d);self.snapshot(self.root/f'{w:03}_fit{j}.npz')
        r,d=self.block('trial',w,0);co.update(d);kept={}
        for (k,a),m in self.mm.items():
            for lab,ch,bank,weights in [('live','new',self.wide,m.w),('global','newglobal',self.small,m.global_w())]:
                tag=k+'_'+a+'_';diff=r[tag+ch]['ticks']-r[tag+lab]['ticks']
                if diff>0:bank[k,a]=weights.copy()
                kept[tag+lab]=int(diff)
        for k in K:
            diff=r[k+'_reply_new']['ticks']-r[k+'_reply_live']['ticks']
            if diff>0:self.rlive[k]=tuple(v.copy() for v in self.rnew[k])
            kept[k+'_reply_live']=int(diff)
        save(self.root/f'{w:03}_adopt.json',kept);return co
    def blind(self,w):
        self.snapshot(self.root/'frozen.npz');co=Counter()
        for j in range(self.cfg['blind_panels']):
            _,d=self.block('blind',w,j);co.update(d)
        return co
def child(i,conn):
    try:
        B.setup_cpu();s=Life(i,R,C);conn.send(('ready',i))
        while True:
            ph,w=conn.recv()
            if ph=='train':conn.send(('trained',s.wave(w)))
            else:
                assert ph=='blind';conn.send(('done',s.blind(w)));break
    except BaseException:
        t=traceback.format_exc();(R/f'{i}_failure.txt').write_text(t,encoding='utf8');conn.send(('failed',t));raise
    finally:conn.close()
def main():
    assert read(E372/'run2/report/summary.json')['complete'];R.mkdir();ctx=mp.get_context('spawn');pp=[];ww=[];cost=Counter();fc=Counter();b=0;ok=False
    paths=[E/'contract.json',E/'MODEL.md',E/'arena373.py',Path(__file__),ROOT/'src/rfl_test_abstention_v373/__init__.py',ROOT/'src/rfl_costed_observation_v371/__init__.py',E372/'run2/exit.json',*[E372/'run2'/str(i)/'frozen.json' for i in C['sources']],*[E371/'run1'/str(i)/'frozen.npz' for i in C['sources']]]
    save(R/'start.json',dict(utc=utc(),pins=B.pin(paths)))
    def collect(what):
        res=[]
        for p in pp:
            lab,d=p.recv()
            if lab!=what:raise RuntimeError((lab,d))
            res.append(d)
        return res
    try:
        for i in C['sources']:
            p,q=ctx.Pipe();w=ctx.Process(target=child,args=(i,q));w.start();q.close();ww.append(w);pp.append(p)
        assert collect('ready')==C['sources'];clock=time.monotonic();save(R/'training_start.json',dict(utc=utc(),target_seconds=C['seconds']))
        with (R/'waves.jsonl').open('x',encoding='utf8',buffering=1) as f:
            while b<C['max_waves']:
                for p in pp:p.send(('train',b))
                for d in collect('trained'):cost.update(d)
                b+=1;elapsed=time.monotonic()-clock;f.write(json.dumps(dict(waves=b,seconds=elapsed,physical=cost))+'\n')
                if elapsed>=C['seconds']:break
        tm=time.monotonic()-clock;save(R/'training_end.json',dict(waves=b,seconds=tm,utc=utc(),stop='clock' if tm>=C['seconds'] else 'wave_cap',physical=cost))
        for p in pp:p.send(('blind',b))
        for d in collect('done'):fc.update(d)
        for w in ww:w.join()
        ok=all(w.exitcode==0 for w in ww)
    finally:
        if not ok:
            for w in ww:
                if w.is_alive():w.terminate()
            for w in ww:w.join()
        for p in pp:p.close()
        save(R/'exit.json',dict(complete=ok,waves=b,utc=utc(),training=cost,blind=fc))
    assert ok
if __name__=='__main__':main()
