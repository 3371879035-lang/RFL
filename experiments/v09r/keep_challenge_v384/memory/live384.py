"""Separate prospective trial for archived experience as evidence. The t3 proposals are committed from the still-live agent, before any candidate terminal is opened."""
from pathlib import Path
import os,sys
E=Path(__file__).resolve().parent;D=E.parent;sys.path.insert(0,str(D))
from arena384 import Study as Parent,rd,read,save,dump,utc,B,K,Counter,public,prev,M,np,gzip,json
from learn383 import Timing,context,value
from learn384 import features,CATS,winner
from path384 import Forecast,prefix,selection
from concurrent.futures import ProcessPoolExecutor
import argparse,time,traceback
D3=D.parent/'receipt_timing_v383';F=E/'frozen';C=read(E/'native_contract.json');ROLES=C['roles']
class Live(Parent):
    def load(self):
        w=D3/'run1'/str(self.i);f=rd(w/'frozen383.npz');self.past_admitted=read(w/'adopt.json');self.m={};self.past_accounts={};self.past_bank={}
        ht=read(F/f'source{self.i}.json');bank=rd(F/f'prefix{self.i}.npz')
        for k in K:
            t=k+'_';m=Timing(f[t+'wn'].shape[0],self.cfg)
            for a in m.snapshot():setattr(m,a,f[t+a])
            self.m[k]=m;self.past_accounts[k]=Forecast(ht[k]);self.past_bank[k]=tuple(bank[t+a] for a in ('prefix','goal','root'))
    def block_live(self,ph,j):
        d=self.d/f'{j}_{ph}';d.mkdir();cfg=self.cfg
        with open(os.devnull,'w') as f:self.f=f;P=self.frame(ph,j);h=self.early_inputs(P,j,ph,d)
        ix=h['ix'];n=len(ix);ii=np.arange(n);g=h['goal'];pu=public(P,ix);h1=prev.frame(pu['arr']);b0=rd(d/'before.npz');rng=h['rng'];order=rng.permutation(n);rand=rng.random(n);fu=rng.random(n);di={};un=np.zeros(n,bool);ask=dict(order=order,rand=rand,fake=fu)
        for k in K:
            t=k+'_';xx=h['x'][k];bb=h['b'][k]^(M.score(xx,h['p'][k],self.early[k])>0);bc=np.array([self.bk[k].get(prev.sig(v,u,o),np.zeros(3,int)) for v,u,o in zip(xx,g,pu['offer'])])
            co=np.c_[xx,bb,np.eye(4)[pu['offer']],h1,(bc[:,0]>0)&(bc[:,2]>0),np.log1p(bc.sum(1))];pen=self.policy[k].propose(co,g,b0[t+'loc_q'],order,rand,fu);un|=pen.ask;di[k]=dict(co=co,pen=pen);ask[t+'core']=co;ask[t+'ask']=pen.ask
        dump(d/'before_read.npz',ask);paid=h['notice'].copy();new=un&(paid<0);paid[new]=self.notice(P,ix,new)[new];early={}
        for k,z in di.items():
            t=k+'_';pl=self.policy[k].commit(z['pen'],paid[z['pen'].ask]);z.update(pl=pl,e=pl['early_offer'],cmd=pl['command']);early[t+'e']=z['e'];early[t+'cmd']=z['cmd'];early[t+'paid']=np.where(z['pen'].ask,paid,-1)
        dump(d/'early.npz',early);p2={};s2={};pool={};obs3={}
        def reach(l,e):
            key=l,e
            if key not in s2:
                p2[key]=self.reach(P,ix[l],e);v=p2[key].public();s2[key]=[*v[0],v[1]]
            return s2[key]
        def step(l,e,u):
            ep=p2.pop((l,e)) if (l,e) in p2 else self.reach(P,ix[l],e);ep.when=2;ep.move=None if s2[l,e][9]==u else u;ep.step();assert ep.receipt['submitted']==u and ep.receipt['executed']==ep.trace[-1].at.action
            if ep.live:v=ep.public();ob=[*v[0],v[1]]
            else:ob=[-1]*10
            # At this point no third action has been submitted or terminal outcome requested.
            return ep,(ob,int(ep.receipt['executed']),bool(ep.live))
        pbefore={}
        for k,z in di.items():
            t=k+'_';ob=np.asarray([reach(l,int(e)) for l,e in enumerate(z['e'])]);c=z['cmd'];local=np.zeros((n,5,3));nat=np.full(n,-1,int)
            for s in (0,1):
                idx=ii[(c==2)==bool(s)]
                if len(idx):nat[idx],local[idx]=self.branch(k,z['co'][idx],g[idx],s,ob[idx])
            resp=self.policy[k].respond(z['pl'],ob,nat,local);req=np.where(resp==0,ob[:,9],resp-1);xx=context(z['co'],g,z['e'],c,req,ob,local);b=self.m[k].begin(xx,req);w=b['when'] if self.past_admitted[t+'timing'] else np.zeros(n,int);imm=(w==1)&(b['now']>0);u=np.where(imm,b['now']-1,req)
            z.update(x=xx,b=b,w=w,imm=imm,u=u,ob=ob);pbefore[t+'obs']=ob;pbefore[t+'nat']=nat;pbefore[t+'local']=local;pbefore[t+'parent_base']=req;pbefore[t+'x']=xx;pbefore[t+'when']=w;pbefore[t+'imm']=imm;pbefore[t+'req']=u
        dump(d/'t2_issued.npz',pbefore);pre={};keys=set()
        for k,z in di.items():
            t=k+'_';trip=[(l,int(e),int(u)) for l,(e,u) in enumerate(zip(z['e'],z['u']))]
            for key in trip:
                if key not in obs3:pool[key],obs3[key]=step(*key)
            vals=[obs3[ky] for ky in trip];ob=np.asarray([item[0] for item in vals]);a2=np.asarray([item[1] for item in vals]);live=np.asarray([item[2] for item in vals]);old=np.full(n,-1,int);idx=ii[z['w']==2]
            if len(idx):sub={a:v[idx] for a,v in z['b'].items()};old[idx]=self.m[k].arrived(z['x'][idx],sub,ob[idx],live[idx],a2[idx])['receipt']-1
            elig=ii[live&~z['imm']&(old<0)];X=features(g[elig],z['ob'][elig],z['u'][elig],ob[elig],a2[elig]);H=np.asarray([ownpast(pool[trip[l]]) for l in elig],int).reshape(-1,22);S=selection(self.past_bank[k],X[:,0].astype(int),rng);p,wt=self.past_accounts[k].predict(X,H,S);nom=ob[elig,9];ops={r:winner(q@CATS,nom) for r,q in p.items()}
            keys.update((*key,int(a)) for key,a in zip(trip,old))
            for r,v in ops.items():
                keys.update((*trip[l],int(u)) for l,u in zip(elig,v));pre[t+r+'_action']=v;pre[t+r+'_p']=p[r]
            for nm,v in dict(ob3=ob,act=a2,live=live,base3=old,elig=elig,X=X,H=H,S=S,weight=wt).items():pre[t+nm]=v
            z.update(trip=trip,old=old,elig=elig,ops=ops,nom=nom)
        dump(d/'frozen_choices_before_finishing.npz',pre);held=ph=='blind'
        if held:
            for z in di.values():
                for l,nom in zip(z['elig'],z['nom']):keys.update((*z['trip'][l],a) for a in range(4) if a!=nom)
        ends={};pc=Counter(opened=len(P['ids']),upstream=n,inherited=h['reads'],new_reads=int(new.sum()))
        with gzip.open(d/'routes.jsonl.gz','xt',encoding='utf8',compresslevel=1) as fo:
            for key in sorted(keys):
                l,e,u,v=key;ky=key[:3];ep=pool.pop(ky) if ky in pool else step(*ky)[0]
                if v>=0:assert ep.live and ep.public()[1]!=v;ep.when=3;ep.move=v
                te=ep.finish();path=[[[int(j) for j in row[0]],int(row[1]),int(row[2])] for row in B.p.compact(te)];ends[key]=int(te.result),len(path);pc.update(routes=1,route_steps=len(path));fo.write(json.dumps([*key,int(te.result),path],separators=(',',':'))+'\n')
        assert not p2 and not pool;out={};sc={}
        for k,z in di.items():
            t=k+'_';trip=z['trip'];el=z['elig'];gg=g[el];zb=np.array([ends[(*ky,int(v))][0] for ky,v in zip(trip,z['old'])]);out[t+'zbase']=zb;sc[k]={}
            for r,a in z['ops'].items():
                raw=np.array([ends[(*trip[l],int(v))][0] for l,v in zip(el,a)]);y=value(zb[el],raw,gg);out[t+r+'_z']=raw;out[t+r+'_y']=y;sc[k][r]=int(y.sum())
                if held:out[t+r+'_retained']=y if self.ad[k,r] else y*0
            if held:out[t+'all_z']=np.array([[ends[(*trip[l],a if a!=nom else -1)][0] for a in range(4)] for l,nom in zip(el,z['nom'])]).reshape(-1,4)
        dump(d/'terminal.npz',out);ff=P['f'];at={int(v):j1 for j1,v in enumerate(ff['at'])};elig=set(ix);tail=[];over=0
        for pos,root in enumerate(P['ids']):
            h0=at.get(pos);ep=ff['ep'][pos]
            if h0 in elig:over+=len(ep.trace);continue
            if h0 is None:
                ti=ff['ts'][pos];key=None if ti<0 else B.path_key(ti,ff['s0'][pos] if ti==0 else ff['s1'][pos])
            else:key=(1,int(P['a'][h0])) if P['orig'][h0] else None
            if key is not None:over+=len(ep.trace);ep=B.p.Port(*self.native_args(root),when=key[0],move=key[1])
            te=ep.finish();tail.append([root,int(te.result),len(te.trace)])
        tail=np.asarray(tail,int).reshape(-1,3);dump(d/'tail.npz',dict(rows=tail));pc.update(prefix=over,tail_steps=int(tail[:,2].sum()),steps=pc['route_steps']+over+int(tail[:,2].sum()));self.free(P);save(d/'done.json',dict(physical=pc,scores=sc));return pc,sc
def ownpast(ep):
    return np.asarray([[*s.at.x,s.at.base,s.at.action] for s in ep.trace[:2]],int).ravel()
def worker(args):
    i,cfg,r=args
    try:
        B.setup_cpu();s=Live(i,cfg,r);s.load();p,c=s.block_live('trial',0);s.ad={(k,role):c[k][role]>0 for k in K for role in ROLES};save(s.d/'adopt.json',{k+'_'+a:v for (k,a),v in s.ad.items()});b=Counter()
        for j in range(cfg['blind_panels']):b.update(s.block_live('blind',j)[0])
        return p,b
    except BaseException:(r/f'failure_{i}.txt').write_text(traceback.format_exc(),encoding='utf8');raise
def main():
    pp=argparse.ArgumentParser();pp.add_argument('--wire',action='store_true');a=pp.parse_args();cfg=dict(C);r=E/('livewire2' if a.wire else 'live1')
    if a.wire:cfg.update(seed=38411383,lottery=38419559,sources=[0],phases=dict(practice=240,trial=240,blind=240),starts=dict(practice=991000000,trial=995000000,blind=999000000),blind_panels=1)
    r.mkdir();files=[Path(__file__),E/'path384.py',E/'native_contract.json',E/'QUESTION.md',F/'done.json']+[F/f'source{i}.json' for i in cfg['sources']]+[F/f'prefix{i}.npz' for i in cfg['sources']]
    save(r/'start.json',dict(cfg=cfg,utc=utc(),pins=B.pin(files)));ok=False;co=[Counter(),Counter()];ts=time.monotonic()
    try:
        with ProcessPoolExecutor(max_workers=min(4,len(cfg['sources']))) as pool:
            for row in pool.map(worker,[(i,cfg,r) for i in cfg['sources']]):
                for x,y in zip(co,row):x.update(y)
        ok=True
    finally:save(r/'exit.json',dict(complete=ok,utc=utc(),elapsed=time.monotonic()-ts,physical=dict(trial=co[0],blind=co[1])))
if __name__=='__main__':main()
