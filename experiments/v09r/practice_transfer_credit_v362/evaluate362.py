"""Fresh, price matched practice, try then blind. No receiver labels at action time."""
from base362 import *
from rfl_practice_transfer_credit_v362 import (ARMS,ORDER,V,features,fit_rank,rank,append_history,empty_history)

def fitted(i):
    rows=[];ks=[];ts=[];ns={}
    for j in C['sources']:
        if j==i:continue
        with np.load(TE/f'{j}_paid.npz') as d:rows.append(d['features']);ks.append(d['local'])
        with np.load(TE/f'{j}_teachA_credits.npz') as d:ca=d['n_changed_better_worse_net']
        ts.append(100.*ca[:,-1]/ca[:,0]);ns[j]=len(ca)
    model=fit_rank(np.concatenate(rows),np.concatenate(ks),np.concatenate(ts),C['meta_ridge'])
    return model,ns

class Trial(Base):
    def __init__(self,i,st,head,prior,meta):
        super().__init__(i,st,head,prior);self.meta=meta
    def challenge(self,ids,mem,s,b,t,wave,W,past,before):
        f,a,q,phi,fields,gs,co,pre,d=self.get('challenge',ids,True,mem)
        row=dict(z=d,x=s['x'],pre=pre,u=s['u'],e=s['e'],b=influence(phi,s['phi'],mem.P))
        _,_,full,di=alternatives(self.head,row);ok=di==0;act=pre>0
        pub=design(d,pre,full);h,base=self.counterexample_prior.read(pub)
        pos=f['at'];roots=[ids[f['used'][z]] for z in pos]
        perm=self.grp.permutation(len(a));baskets=groups(co,gs,act,ok,perm,C['group'])
        scores={'P':soft(base)[:,2],'L':soft(base+h@W['L'])[:,2]}
        for j,k in enumerate(('K','T')):
            X=features(pub,h,base,ok,W[k],past[k],C['online_ridge'])
            scores[k]=rank(self.meta,X)[:,j]
        tickets=[dict(group=g,U=int(self.uniform.choice(g)),**{k:max(g,key=v.__getitem__) for k,v in scores.items()}) for g in baskets]
        ui=np.array([x['U'] for x in tickets],int)
        probes={k:[((base[ui]+h[ui]@w[k])@V>0.).tolist() for w in (before,W)] for k in ARMS} if wave else {}
        log(self.f,'challenge_seal',ph='challenge',bout=b,anchor=t,wave=wave,ids=roots,**fields,pre=pre.tolist(),full=full.tolist(),
            perm=perm.tolist(),scores={k:v.tolist() for k,v in scores.items()},tickets=tickets,probes=probes)
        paid=sorted({row[k] for row in tickets for k in ARMS});facts={};length={}
        for j in paid:
            z=pos[j];hi=f['used'][z];rid=ids[hi];op,arr=f['op'][hi],f['arr'][z]
            bp=self.path(rid,'challenge',None,f['ep'][hi],op,arr)
            cp=self.extra(rid,'challenge',(1,int(a[j])),op,arr,bp)
            facts[j]=int(label(act[j],utility(bp[0],cp[0],gs[j])))
            length[j]=(bp[1],cp[1])
        screening=len(f['used'])-len(paid);self.screen+=screening
        out={};nextw={}
        for k in ARMS:
            ii=np.array([r[k] for r in tickets],int);y=np.array([facts[j] for j in ii],int)
            past[k]=append_history(past[k],h[ii],base[ii],y)
            nextw[k],grad=adapt(*past[k],C['online_ridge'])
            out[k]=dict(y=y.tolist(),grad=grad,n=len(past[k][2]),
                logical_steps=int(len(f['used'])-len(ii)+sum(sum(length[j]) for j in ii)),
                challenge_branch_steps=int(sum(length[j][0 if act[j] else 1] for j in ii)),pair_steps=int(sum(sum(length[j]) for j in ii)))
        log(self.f,'experience_update',bout=b,wave=wave,unique=len(paid),screen_only_steps=screening,arms=out)
        return nextw
    def panel(self,ph,ids,mem,s,b,t,W,mid,selected=None):
        f,a,fields,gs,co,pre,full,ok,act,h,base=self.inspect(ph,ids,False,mem,s)
        candidates={'O':soft(base),**{k:soft(base+h@W[k]) for k in ARMS}}
        if ph=='blind':
            candidates.update({k+'3':soft(base+h@mid[k]) for k in ('T','L','U')})
        flip={'Z':np.zeros(len(a),bool),**{k:flips(ok,v) for k,v in candidates.items()}}
        score={k:v[:,2]-v[:,0] for k,v in candidates.items()}
        perm=self.grp.permutation(len(a))
        if ph=='blind':
            flip.update(equal_count(co,gs,act,ok,perm,flip['T'],{k+'eq':score[k] for k in ('O','U','P','L','K')}))
        send={k:act^v for k,v in flip.items()}
        log(self.f,'panel_seal',ph=ph,bout=b,anchor=t,ids=[ids[j] for j in f['at']],**fields,pre=pre.tolist(),
            full=full.tolist(),perm=perm.tolist(),expected_flip={k:v.tolist() for k,v in score.items()},
            send={k:v.tolist() for k,v in send.items()},retained=selected)
        index={v:j for j,v in enumerate(f['at'])};tot=Counter({k:0 for k in ORDER});bill=Counter()
        for z,rid in enumerate(ids):
            st=f['ts'][z];S=None if st<0 else path_key(st,f['s0'][z] if st==0 else f['s1'][z])
            op,arr=f['op'][z],f['arr'][z];bg=self.path(rid,ph,None,f['ep'][z],op,arr)
            j=index.get(z)
            if j is not None:
                assert S is None
                alt=self.extra(rid,ph,(1,int(a[j])),op,arr,bg)
                y=utility(bg[0],alt[0],f['g'][z]);d=int(label(act[j],y))
                for k in ORDER:tot[k]+=int(flip[k][j])*d
                bill.update(pairs=1,alt_steps=alt[1])
            elif S is not None:self.extra(rid,ph,S,op,arr,bg)
        log(self.f,'panel_end',ph=ph,bout=b,relative=dict(tot),bill=dict(bill))
        return tot
    def run(self):
        bags={k:[r for pair in zip(self.ids[k+'_near'],self.ids[k+'_tight']) for r in pair] for k in ('buy','challenge','try','blind')}
        for b,t in enumerate(C['origins']):
            def sl(k,w,which):return bags[k][w*which:w*(which+1)]
            mem=self.start_at(t);s=self.buy(sl('buy',C['buy_per_bout'],b),mem,b,t)
            W={k:np.zeros((33,3)) for k in ARMS};past={k:empty_history() for k in ARMS};states=[W]
            for wave in range(C['waves']):
                W=self.challenge(sl('challenge',C['challenge_wave'],b*C['waves']+wave),mem,s,b,t,wave,W,past,states[max(0,wave-1)])
                states.append(W)
            np.savez_compressed(EV/f'{self.i}_{b}_responses.npz',**{k:np.stack([st[k] for st in states]) for k in ARMS})
            mid=states[C['waves']//2]
            scores=self.panel('try',sl('try',C['try_per_bout'],b),mem,s,b,t,W,mid)
            selected={k:max(v,key=scores.__getitem__) for k,v in [('all',ORDER),('T_or_Z',('Z','T')),('T_or_P',('P','T'))]}
            log(self.f,'retain',bout=b,chosen=selected,relative=dict(scores))
            self.panel('blind',sl('blind',C['blind_per_bout'],b),mem,s,b,t,W,mid,selected)
        cost=dict(self.cost,screen_only_steps=self.screen,total_steps=self.cost['steps']+self.screen)
        y=dict(i=self.i,world=self.s.world,cost=cost);log(self.f,'end',**y);return y
def work(i):
    try:
        setup_cpu();head,prior=models(i);meta,ns=fitted(i)
        np.savez(EV/f'{i}_meta.npz',**meta)
        save(EV/f'{i}_fit.json',dict(i=i,sources=ns,rows=sum(ns.values()),target=['local','teachA_net_per_100'],method='same ridge two columns'))
        with gzip.open(EV/f'{i}.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:y=Trial(i,f,head,prior,meta).run()
        save(EV/f'{i}.json',y);print('completed',i,y['cost'],flush=True)
    except Exception:
        (EV/f'{i}_failure.txt').write_text(traceback.format_exc(),encoding='utf8');raise
def main():
    assert read(TE/'exit.json')['complete'];EV.mkdir();st=time.monotonic();ok=False
    files=[Path(__file__),E/'MODEL.md',E/'contract.json',E/'base362.py',ROOT/'src/rfl_practice_transfer_credit_v362/__init__.py',TE/'start.json',TE/'exit.json',
        *(TE/f'{i}_paid.npz' for i in C['sources']),*(TE/f'{i}_teachA_credits.npz' for i in C['sources']),
        *(prev359.R/f'{i}_scope.pt' for i in C['sources']),*(prev361.R/f'{i}_prior.pt' for i in C['sources'])]
    save(EV/'start.json',dict(utc=old.m.utc(),pins=pin(files)))
    try:
        with ProcessPoolExecutor(max_workers=C['workers']) as pool:list(pool.map(work,C['sources']))
        ok=True
    finally:
        done=[i for i in C['sources'] if (EV/f'{i}.json').exists()];cost=Counter()
        for i in done:cost.update(read(EV/f'{i}.json')['cost'])
        ok=ok and done==C['sources'] and cost['episodes']<=C['max_eval_episodes'] and cost['total_steps']<=C['max_eval_steps']
        save(EV/'exit.json',dict(complete=ok,done=done,cost=cost,seconds=time.monotonic()-st,utc=old.m.utc()))
    assert ok
if __name__=='__main__':main()
