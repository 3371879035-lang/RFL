"""Actual equal-ticket interventions on cases where two existing policies agree."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import gzip,io,sys,time,traceback
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
E=Path(__file__).resolve().parent;ROOT=E.parents[2]
sys.path[:0]=[str(E.parent/'decision_credit_v360'),str(ROOT/'src')]
import run360 as parent
from run360 import (prev359,prev,p,old,ancestor,v353,v355,v356,v357,v358,read,save,log,load,legacy_tight,
    path_key,utility,Challenger,ProposalHead,Calibrator,Learner,Ranker,Memory,DIM,Scope,influence,np,torch)
from rfl_decision_credit_v360 import alternatives
from rfl_challenging_consensus_v361 import (TICKETS,ORDER,H,design,label,soft,groups,purchase,flips,equal_count,historical_fit,adapt)
C=read(E/'contract.json');R=E/'run1'

def prep(i):
    scope=Scope(0);scope.load_state_dict(torch.load(prev359.R/f'{i}_scope.pt',weights_only=True,map_location='cpu'));scope.eval()
    xx=[];labels=[];by=Counter()
    with np.load(prev359.R/f'{i}_archive.npz') as f:
        for j in range(48):
            r={k:f[f'{j}_{k}'] for k in ('z','pre','x','u','e','b','y')}
            _,pre,full,di=alternatives(scope,r);ok=di==0;act=pre>0.;out=label(act,r['y'])
            xx.append(design(r['z'],pre,full)[ok]);labels.append(out[ok])
            by.update(total=len(ok),consensus=int(ok.sum()),keep=int((ok&~act).sum()),send=int((ok&act).sum()),
                good=int((ok&(out==1)).sum()),harm=int((ok&(out==-1)).sum()),neutral=int((ok&(out==0)).sum()))
    model,loss=historical_fit(np.concatenate(xx),np.concatenate(labels),C['seed']*5+i,C)
    torch.save(model.state_dict(),R/f'{i}_prior.pt')
    save(R/f'{i}_fit.json',dict(i=i,counts=by,epochs=C['epochs'],updates=C['epochs']*((by['consensus']+C['batch']-1)//C['batch']),loss=loss))
    return scope,model

class Study(prev359.Study):
    def __init__(self,i,stream,head,prior):
        p.Study.__init__(self,i,io.StringIO())
        self.f=stream
        self.seed=C['seed']+i
        s=self.s
        s.seed=self.seed
        s.arena=old.v.ChangingArena(self.seed)
        s.arena.set_world(s.world)
        s.modes={}
        self.ids={}
        for j,(ph,(start,n)) in enumerate(C['banks'].items()):
            bags=[s.arena.allocate(start+h*C['stride'],n,z) for h,z in enumerate(C['zones'])]
            ids=self.ids[ph]=[r for row in zip(*bags) for r in row]
            s.modes.update(zip(ids,old.m.old.prev.prev.old.old.prev.slots(self.seed*53+137*j,len(ids)),strict=True))
            if ph.endswith('_tight'):
                for r in ids:
                    s.arena.specs[r]=legacy_tight(s.arena.specs[r])
        for a in ('N','W'):
            load(self.proposers[a].net,p.R/f'{i}_actor_{a}.npz')
        load(self.timers['A'].net,p.R/f'{i}_A_4608.npz')
        self.prior350=Challenger(self.seed,old.C['lr'])
        load(self.prior350.net,old.R/f'{i}_A_{old.LAST}.npz')
        self.kept349=read(p.R/f'{i}.json')['keep']['A']
        self.priors={'A':ProposalHead(self.seed,v353.C['lr'])}
        load(self.priors['A'].net,v353.R/f'{i}_A_{v353.LAST}.npz')
        self.calibrators={'F':Calibrator(self.seed,ancestor.C['lr'])}
        load(self.calibrators['F'].net,ancestor.R/f'{i}_F_{ancestor.LAST}.npz')
        self.inc=Learner(self.seed,ancestor.C['lr'])
        self.chal=Learner(self.seed,ancestor.C['lr'])
        load(self.inc.net,v355.R/f'{i}_U_{v355.LAST}.npz')
        load(self.chal.net,v356.R/f'{i}_G_{v356.LAST}.npz')
        self.fr=Ranker(v357.C['rank_lr'],v357.C['prior_precision'])
        load(self.fr.net,v357.R/f'{i}_T_{v357.LAST}.npz')
        self.hist=Calibrator(self.seed,v357.C['gate_lr'])
        load(self.hist.net,v357.R/f'{i}_gate_{v357.LAST}.npz')
        self.head=head;self.prior=prior;self.screen=0
        with np.load(prev.R/f'{i}_acquisition.npz') as f:self.acq=f['D4'].copy()
        self.rng=np.random.default_rng(self.seed*83+11)
        self.grp=np.random.default_rng(self.seed*89+17)
        self.uniform=np.random.default_rng(self.seed*97+23)
        log(self.f,'origin',i=i,world=s.world,seed=self.seed)
    def inspect(self,ph,ids,practice,mem,s):
        f,a,q,phi,fields,gs,co,pre,d=self.get(ph,ids,practice,mem)
        row=dict(z=d,x=s['x'],pre=pre,u=s['u'],e=s['e'],b=influence(phi,s['phi'],mem.P))
        _,_,full,di=alternatives(self.head,row);ok=di==0;act=pre>0
        h,base=self.prior.read(design(d,pre,full))
        return f,a,fields,gs,co,pre,full,ok,act,h,base
    def challenge(self,ids,mem,s,b,t,wave,W,past):
        f,a,fields,gs,co,pre,full,ok,act,h,base=self.inspect('challenge',ids,True,mem,s)
        pos=f['at'];roots=[ids[f['used'][z]] for z in pos]
        perm=self.grp.permutation(len(a));baskets=groups(co,gs,act,ok,perm,C['group'])
        prior=soft(base)[:,2];updated=soft(base+h@W['L'])[:,2]
        tickets=purchase(baskets,pre,full,prior,updated,self.uniform)
        log(self.f,'challenge_seal',ph='challenge',bout=b,anchor=t,wave=wave,ids=roots,**fields,pre=pre.tolist(),
            full=full.tolist(),perm=perm.tolist(),p_history=prior.tolist(),p_online=updated.tolist(),tickets=tickets)
        paid=sorted({row[k] for row in tickets for k in TICKETS});facts={};length={}
        for j in paid:
            z=pos[j];hi=f['used'][z];rid=ids[hi];op,arr=f['op'][hi],f['arr'][z]
            basepath=self.path(rid,'challenge',None,f['ep'][hi],op,arr)
            candidate=self.extra(rid,'challenge',(1,int(a[j])),op,arr,basepath)
            facts[j]=int(label(act[j],utility(basepath[0],candidate[0],gs[j])))
            length[j]=(basepath[1],candidate[1])
        # Non-purchased live ports that reached t=1 have advanced exactly one actual step.
        screening=len(f['used'])-len(paid);self.screen+=screening
        out={};nextw={}
        for k in TICKETS:
            ii=np.array([r[k] for r in tickets],int);y=np.array([facts[j] for j in ii],int)
            past[k][0].append(h[ii]);past[k][1].append(base[ii]);past[k][2].append(y)
            hx,lx,yx=[np.concatenate(v) for v in past[k]]
            nextw[k],grad=adapt(hx,lx,yx,C['online_ridge'])
            out[k]=dict(y=y.tolist(),grad=grad,n=int(len(yx)),
                logical_steps=int(len(f['used'])-len(ii)+sum(sum(length[j]) for j in ii)),
                challenge_branch_steps=int(sum(length[j][0 if act[j] else 1] for j in ii)),
                pair_steps=int(sum(sum(length[j]) for j in ii)))
        log(self.f,'experience_update',bout=b,wave=wave,unique=len(paid),screen_only_steps=screening,arms=out)
        return nextw
    def panel(self,ph,ids,mem,s,b,t,W,mid,selected=None):
        f,a,fields,gs,co,pre,full,ok,act,h,base=self.inspect(ph,ids,False,mem,s)
        candidates={'O':soft(base),**{k:soft(base+h@W[k]) for k in TICKETS}}
        if ph=='blind':
            candidates.update({k+'3':soft(base+h@mid[k]) for k in ('L','U')})
        flip={'Z':np.zeros(len(a),bool),**{k:flips(ok,v) for k,v in candidates.items()}}
        score={k:v[:,2]-v[:,0] for k,v in candidates.items()}
        perm=self.grp.permutation(len(a))
        if ph=='blind':
            flip.update(equal_count(co,gs,act,ok,perm,flip['L'],{k+'eq':score[k] for k in ('O','U','M','P')}))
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
            W={k:np.zeros((H+1,3)) for k in TICKETS};past={k:[[],[],[]] for k in TICKETS};states=[W]
            for wave in range(C['waves']):
                W=self.challenge(sl('challenge',C['challenge_wave'],b*C['waves']+wave),mem,s,b,t,wave,W,past)
                states.append(W)
            np.savez_compressed(R/f'{self.i}_{b}_responses.npz',**{k:np.stack([st[k] for st in states]) for k in TICKETS})
            mid=states[C['waves']//2]
            scores=self.panel('try',sl('try',C['try_per_bout'],b),mem,s,b,t,W,mid)
            selected={k:max(v,key=scores.__getitem__) for k,v in [('all',ORDER),('L_or_U',('U','L')),('L_or_Z',('Z','L'))]}
            log(self.f,'retain',bout=b,chosen=selected,relative=dict(scores))
            self.panel('blind',sl('blind',C['blind_per_bout'],b),mem,s,b,t,W,mid,selected)
        cost=dict(self.cost,screen_only_steps=self.screen,total_steps=self.cost['steps']+self.screen)
        y=dict(i=self.i,world=self.s.world,cost=cost);log(self.f,'end',**y);return y
def work(i):
    try:
        torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
        head,prior=prep(i)
        with gzip.open(R/f'{i}.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:y=Study(i,f,head,prior).run()
        save(R/f'{i}.json',y);print('complete',i,y['cost'],flush=True)
    except Exception:
        (R/f'{i}_first_failure.txt').write_text(traceback.format_exc(),encoding='utf8');raise
def main():
    assert read(parent.R/'exit.json')['complete'];R.mkdir()
    pins=[Path(__file__),E/'MODEL.md',E/'contract.json',ROOT/'src/rfl_challenging_consensus_v361/__init__.py',
        parent.E/'run360.py',parent.R/'start.json',parent.R/'exit.json',prev359.E/'run359.py',
        ROOT/'src/rfl_experience_scope_v359/__init__.py',ROOT/'src/rfl_decision_credit_v360/__init__.py',
        *(prev359.R/f'{i}_archive.npz' for i in C['sources']),*(prev359.R/f'{i}_scope.pt' for i in C['sources']),
        *(prev.R/f'{i}_acquisition.npz' for i in C['sources'])]
    save(R/'start.json',dict(utc=old.m.utc(),pins={z.relative_to(ROOT).as_posix():old.v.digest(z) for z in pins}))
    st=time.monotonic();ok=False
    try:
        with ProcessPoolExecutor(max_workers=C['workers']) as pool:list(pool.map(work,C['sources']))
        ok=True
    finally:
        done=[i for i in C['sources'] if (R/f'{i}.json').exists()];cost=Counter()
        for i in done:cost.update(read(R/f'{i}.json')['cost'])
        ok=ok and done==C['sources'] and cost['episodes']<=C['max_episodes'] and cost['total_steps']<=C['max_steps_including_screen']
        save(R/'exit.json',dict(complete=ok,done=done,cost=cost,seconds=time.monotonic()-st,utc=old.m.utc()))
    assert ok
if __name__=='__main__':main()
