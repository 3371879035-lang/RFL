"""Prospective fresh task, actual paired investigation, whole-policy try and then blind."""
from base363 import *
I=tuple(C['investigate']);GATES=tuple(C['learn']);CHOICE=tuple(C['whole_choices'])
def fresh():
    return dict(h=np.empty((0,33)),l=np.empty((0,3)),x=np.empty((0,37),'f'),y=np.empty(0,int),root=np.empty(0,int),
                wave=np.empty(0,int),W=np.zeros((33,3)))
def bookstate(st):
    return history(st['h'],st['l'],st['x'],st['y'],st['W'],C['online_ridge'])
def nets_for(i):
    ns={}
    for k in GATES:
        g=ScopeGate(C['hidden'],C['embed'])
        g.load_state_dict(torch.load(FIT/f'{i}_{k}.pt',weights_only=True,map_location='cpu'));ns[k]=g.eval()
    return ns
class Trial(Base):
    def __init__(self,i,stream,head,prior):
        super().__init__(i,stream,head,prior);self.nets=nets_for(i)
        with np.load(back.EV/f'{i}_meta.npz') as f:self.meta={k:f[k] for k in f}
        self.peak=0.
    def inputs(self,ph,ids,practice,mem,s):
        f,a,q,phi,fields,gs,co,pre,d=self.get(ph,ids,practice,mem)
        row=dict(z=d,x=s['x'],pre=pre,u=s['u'],e=s['e'],b=influence(phi,s['phi'],mem.P))
        _,_,full,di=alternatives(self.head,row);pub=design(d,pre,full);h,l=self.counterexample_prior.read(pub)
        return f,a,fields,gs,co,pre,full,di==0,pre>0,pub,h,l,context(d,pre>0)
    def computed(self,st,h,m,x,shuffle=True):
        score,err=predict(self.nets,bookstate(st),h,m,x,shuffle);self.peak=max(self.peak,err);return score
    def inquiry(self,ids,mem,s,b,t,w,st,pred_st):
        ph='challenge';f,a,fields,gs,co,pre,full,ok,act,pub,h,l,x=self.inputs(ph,ids,True,mem,s)
        pos=f['at'];roots=np.array([ids[f['used'][j]] for j in pos],int)
        perm=self.grp.permutation(len(a));basket=groups(co,gs,act,ok,perm,C['group']);cur=st['T']
        feat=features(pub,h,l,ok,cur['W'],(cur['h'],cur['l'],cur['y']),C['online_ridge'])
        score=rank(self.meta,feat)[:,1];tickets=[dict(group=g,U=int(self.uniform.choice(g)),T=max(g,key=score.__getitem__)) for g in basket]
        ui=np.array([g['U'] for g in tickets],int);probe={}
        if w:
            for k in I:
                pre0=self.computed(pred_st[k],h[ui],l[ui]@V,x[ui],False);post=self.computed(st[k],h[ui],l[ui]@V,x[ui],False)
                for name in ('G','J'):
                    probe[k+name]=[(v[name]>0).tolist() for v in (pre0,post)]
        log(self.f,'challenge_seal',ph=ph,bout=b,anchor=t,wave=w,ids=roots.tolist(),**fields,pre=pre.tolist(),
            full=full.tolist(),perm=perm.tolist(),scoreT=score.tolist(),tickets=tickets,probes=probe)
        idx=sorted({row[k] for row in tickets for k in I});truth={};cost={}
        for j in idx:
            z=pos[j];hh=f['used'][z];r=ids[hh];o,ap=f['op'][hh],f['arr'][z]
            bg=self.path(r,ph,None,f['ep'][hh],o,ap);cp=self.extra(r,ph,(1,int(a[j])),o,ap,bg)
            truth[j]=int(label(act[j],utility(bg[0],cp[0],gs[j])));cost[j]=bg[1]+cp[1]
        prefix=len(f['used'])-len(idx);self.screen+=prefix;new={};out={}
        for k in I:
            ix=np.asarray([j[k] for j in tickets],int);yy=np.asarray([truth[j] for j in ix],int);past=st[k]
            m={f0:np.concatenate((past[f0],v)) for f0,v in [('h',h[ix]),('l',l[ix]),('x',x[ix]),('y',yy),('root',roots[ix]),('wave',np.full(len(ix),w,int))]}
            m['W'],g=adapt(m['h'],m['l'],m['y'],C['online_ridge']);new[k]=m
            pair=sum(cost[j] for j in ix);out[k]=dict(y=yy.tolist(),n=len(m['y']),grad=g,pair_steps=pair,logical_steps=pair+len(f['used'])-len(ix))
        log(self.f,'experience_update',bout=b,wave=w,unique=len(idx),screen_only_steps=prefix,arms=out)
        return new
    def panel(self,ph,ids,mem,s,b,t,st,mid,chosen=None):
        f,a,fields,gs,co,pre,full,ok,act,pub,h,l,x=self.inputs(ph,ids,False,mem,s)
        m=l@V;sc={'O':m};perm=self.grp.permutation(len(a));rids=[ids[j] for j in f['at']]
        for k in I:
            sc.update({k+arm:v for arm,v in self.computed(st[k],h,m,x).items()})
            if ph=='blind':
                mv=self.computed(mid[k],h,m,x,False)
                for arm in ('G','J'):sc[k+arm+'3']=mv[arm]
        flip={'Z':np.zeros(len(a),bool),**{k:ok&(v>0.) for k,v in sc.items()}}
        if ph=='blind':
            for k in I:
                flip.update(equal_count(co,gs,act,ok,perm,flip[k+'J'],{**{k+v+'eq':sc[k+v] for v in ('G','C','D','S')},k+'Oeq':sc['O']}))
        send={k:act^v for k,v in flip.items()}
        log(self.f,'panel_seal',ph=ph,bout=b,anchor=t,ids=rids,**fields,pre=pre.tolist(),full=full.tolist(),perm=perm.tolist(),
            score={k:v.tolist() for k,v in sc.items()},send={k:v.tolist() for k,v in send.items()},retained=chosen)
        np.savez_compressed(EV/f'{self.i}_{b}_{ph}_inputs.npz',root=rids,h=h,m=m,x=x,orig=act,ok=ok,goal=gs,co=co)
        ix={v:j for j,v in enumerate(f['at'])};tot=Counter({k:0 for k in CHOICE});bill=Counter()
        for z,rid in enumerate(ids):
            step=f['ts'][z];S=None if step<0 else path_key(step,f['s0'][z] if step==0 else f['s1'][z])
            o,ap=f['op'][z],f['arr'][z];bg=self.path(rid,ph,None,f['ep'][z],o,ap);j=ix.get(z)
            if j is not None:
                assert S is None
                cp=self.extra(rid,ph,(1,int(a[j])),o,ap,bg);d=int(label(act[j],utility(bg[0],cp[0],gs[j])))
                for k in CHOICE:tot[k]+=int(flip[k][j])*d
                bill.update(pairs=1,alt_steps=cp[1])
            elif S is not None:self.extra(rid,ph,S,o,ap,bg)
        log(self.f,'panel_end',ph=ph,bout=b,relative=dict(tot),bill=dict(bill))
        return tot
    def run(self):
        bags={ph:self.ids_for(ph) for ph in ('buy','challenge','try','blind')}
        for b,t in enumerate(C['origins']):
            def segment(ph,w,n):return bags[ph][w*n:w*n+n]
            mem=self.start_at(t);s=self.buy(segment('buy',b,C['buy_per_bout']),mem,b,t);st={k:fresh() for k in I};states=[st]
            for w in range(C['waves']):
                st=self.inquiry(segment('challenge',b*C['waves']+w,C['challenge_wave']),mem,s,b,t,w,st,states[max(0,w-1)])
                states.append(st)
            for k in I:
                np.savez_compressed(EV/f'{self.i}_{b}_{k}_memory.npz',**{v:z for v,z in st[k].items() if v!='W'},
                    Ws=np.stack([q[k]['W'] for q in states]))
            mid=states[3];scores=self.panel('try',segment('try',b,C['try_per_bout']),mem,s,b,t,st,mid)
            selected={z:max(v,key=scores.__getitem__) for z,v in [('all',CHOICE),('UJ_or_UG',('UG','UJ')),('TJ_or_TG',('TG','TJ')),('TJ_or_Z',('Z','TJ'))]}
            log(self.f,'retain',bout=b,chosen=selected,relative=dict(scores))
            self.panel('blind',segment('blind',b,C['blind_per_bout']),mem,s,b,t,st,mid,selected)
        cost=dict(self.cost,screen_only_steps=self.screen,total_steps=self.cost['steps']+self.screen)
        out=dict(i=self.i,world=self.s.world,cost=cost,peak=self.peak);log(self.f,'end',**out);return out
def work(i):
    try:
        setup_cpu();sc,prior=models(i)
        with gzip.open(EV/f'{i}.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:y=Trial(i,f,sc,prior).run()
        save(EV/f'{i}.json',y);print('completed',i,y['cost'],flush=True)
    except Exception:
        (EV/f'{i}_failure.txt').write_text(traceback.format_exc(),encoding='utf8');raise
def main():
    assert read(FIT/'exit.json')['complete'];EV.mkdir();st=time.monotonic();ok=False
    files=[E/'contract.json',E/'MODEL.md',Path(__file__),E/'base363.py',ROOT/'src/rfl_conditional_lesson_recipient_v363/__init__.py',
        FIT/'start.json',FIT/'exit.json',*sorted(FIT.glob('*.pt')),*(back.EV/f'{i}_meta.npz' for i in C['sources']),
        *(prev361.R/f'{i}_prior.pt' for i in C['sources']),*(prev359.R/f'{i}_scope.pt' for i in C['sources'])]
    save(EV/'start.json',dict(utc=old.m.utc(),pins=pin(files)))
    try:
        with ProcessPoolExecutor(max_workers=C['workers']) as pool:list(pool.map(work,C['sources']))
        ok=True
    finally:
        done=[i for i in C['sources'] if (EV/f'{i}.json').exists()];c=Counter()
        for i in done:c.update(read(EV/f'{i}.json')['cost'])
        ok=ok and done==C['sources'] and c['episodes']<=C['max_episodes'] and c['total_steps']<=C['max_steps']
        save(EV/'exit.json',dict(complete=ok,done=done,cost=c,seconds=time.monotonic()-st,utc=old.m.utc()))
    assert ok
if __name__=='__main__':main()
