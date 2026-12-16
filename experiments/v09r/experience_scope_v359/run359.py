"""V359 real-world sandbox experiment; all actions cached across arms only on identical roots."""
import gzip
import json
import io
import os
import time
import traceback
import sys
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import numpy as np
import torch
E=Path(__file__).resolve().parent
ROOT=E.parents[2]
sys.path[:0]=[str(E.parent/'panel_horizon_transfer_v358b'),str(ROOT/'src')]
import run358b as prev
from run358b import (p,old,ancestor,v353,v355,v356,v357,v358,read,save,log,load,legacy_tight,
    path_key,utility,Challenger,ProposalHead,Calibrator,Learner,Ranker,Memory,DIM,meta_features,matched)
from rfl_practice_value_of_declines_v358 import unpack
from rfl_experience_scope_v359 import ORDER,descriptor,influence,fit,predict

C=read(E/'contract.json')
R=E/'run1'

def inputs(op,arr,g,co,a,q,phi,m0,mem):
    pre=m0+phi@mem.theta
    lev=np.maximum(0.,(phi*(phi@mem.P)).sum(1))**.5
    return pre,descriptor(op,arr,g,co,a,q,pre,lev)

def history(i):
    """Only the old practice prefix: paid support and disjoint genuine probes."""
    try:
        rows={};mem=Memory(DIM,3);pract=Counter()
        with gzip.open(v358.R/f'{i}.jsonl.gz','rt',encoding='utf8') as f:
            b=0
            for line in f:
                r=json.loads(line);ev=r['ev']
                if ev=='open':
                    if r['ph']!='practice':break
                    opening=dict(zip(r['ids'],r['op']));goal=dict(zip(r['ids'],r['goal']))
                elif ev=='arrive':
                    arv=dict(zip(r['ids'],zip(r['obs'],r['cohort'])))
                elif ev=='practice_seal':
                    roots=r['ids'];off=np.asarray(r['offer'],int);index={v:j for j,v in enumerate(roots)}
                    pp=np.asarray([one['take']['L'] for one in r['plan']],int);tt=np.asarray(r['probes'],int)
                    assert not set(pp).intersection(tt)
                    active=set(np.r_[pp,tt].tolist());bg={};ys={}
                    phi=unpack(r['phi'],len(roots));q=np.asarray(r['q0']).reshape(-1,3);m0=q[:,2]-q[:,0]
                    assert np.allclose(r['margins']['L'],m0+phi@mem.theta,rtol=1e-8,atol=1e-10)
                    state=mem if b%2 else Memory(DIM,3)
                    pre,d=inputs([opening[j] for j in roots],[arv[j][0] for j in roots],
                        [goal[j] for j in roots],[arv[j][1] for j in roots],off,q,phi,m0,state)
                    w=influence(phi[tt],phi[pp],state.P)
                elif ev=='path':
                    rid=r['r'];j=index.get(rid)
                    if j in active:
                        if r['slot'] is None:bg[j]=r['z']
                        elif r['slot']==[1,int(off[j])]:ys[j]=utility(bg[j],r['z'],goal[rid])
                elif ev=='learn':
                    assert set(ys)==active
                    u=np.array([ys[j] for j in pp],dtype='d')
                    row=dict(x=d[pp],u=u,e=u-pre[pp],z=d[tt],pre=pre[tt],b=w,y=np.array([ys[j] for j in tt],dtype='f'))
                    rows.update({f'{b}_{k}':v for k,v in row.items()})
                    pract.update(blocks=1,unique_support=len(pp),unique_targets=len(tt))
                    for j in np.r_[pp,tt]:mem.add(phi[j],ys[j]-m0[j])
                    b+=1
        assert b==48
        np.savez_compressed(R/f'{i}_archive.npz',**rows)
        save(R/f'{i}_archive.json',dict(source=i,**pract))
        print('archived',i,dict(pract),flush=True)
    except Exception:
        (R/f'{i}_archive_failure.txt').write_text(traceback.format_exc(),encoding='utf8');raise

def learn_model(i):
    rows=[]
    for j in C['sources']:
        if j==i:continue
        with np.load(R/f'{j}_archive.npz') as f:
            for b in range(48):rows.append({k:f[f'{b}_{k}'] for k in ('x','u','e','z','pre','b','y')})
    seed=C['seed']*3+i
    net,loss=fit(rows,seed,C['epochs'],C['batch_blocks'],C['lr'])
    torch.save(net.state_dict(),R/f'{i}_scope.pt')
    info=dict(sources=[j for j in C['sources'] if j!=i],rows=len(rows),targets=sum(len(a['y']) for a in rows),
        steps=C['epochs']*((len(rows)+C['batch_blocks']-1)//C['batch_blocks']),loss_A_E_R=loss)
    save(R/f'{i}_fit.json',info)
    return net

class Study(v358.Study):
    def __init__(self,i,stream,head):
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
        self.head=head
        with np.load(prev.R/f'{i}_acquisition.npz') as f:self.acq=f['D4'].copy()
        self.rng=np.random.default_rng(self.seed*83+11)
        self.health=[]
        log(self.f,'origin',i=i,world=s.world,seed=self.seed)
    def start_at(self,t):
        m=Memory(DIM,C['action_ridge'])
        if t:
            with np.load(v358.R/f'{self.i}_{t}.npz') as f:
                m.theta=f['actionL'].copy();m.P=f['actionL_inverse'].copy()
        return m
    def get(self,ph,ids,practice,mem):
        f=self.begin(ph,ids,practice)
        a,q,phi,m0,fields=self.offer(f);pos=f['at'];h=f['used'][pos]
        gs=f['g'][h];co=f['cohort'][pos]
        pre,d=inputs([f['op'][v] for v in h],[f['arr'][v] for v in pos],gs,co,a,q,phi,m0,mem)
        return f,a,q,phi,fields,gs,co,pre,d
    def buy(self,ids,mem,b,t):
        f,a,q,phi,fields,gs,co,pre,d=self.get('buy',ids,True,mem)
        ranks=meta_features(phi,q,pre,mem)@self.acq
        groups={}
        for j in self.rng.permutation(len(a)).tolist():
            if pre[j]<=0:groups.setdefault((int(co[j]),int(gs[j])),[]).append(j)
        gs0=[v[k:k+4] for v in groups.values() for k in range(0,len(v),4)]
        pp=np.array([max(g,key=ranks.__getitem__) for g in gs0],int)
        pos=f['at'];who={v:j for j,v in enumerate(pos)};paid=set(pp.tolist())
        roots=[ids[f['used'][z]] for z in pos]
        log(self.f,'buy_seal',ph='buy',bout=b,anchor=t,ids=roots,**fields,pre=pre.tolist(),
            score=ranks.tolist(),groups=gs0,paid=pp.tolist())
        obs={};bill=Counter()
        for z,h in enumerate(f['used']):
            rid=ids[h];op,arr=f['op'][h],f['arr'][z]
            bg=self.path(rid,'buy',None,f['ep'][h],op,arr)
            j=who.get(z)
            if j in paid:
                act=self.extra(rid,'buy',(1,int(a[j])),op,arr,bg)
                obs[j]=utility(bg[0],act[0],f['g'][h]);bill.update(pairs=1,request_steps=act[1],base_steps=bg[1])
        u=np.array([obs[j] for j in pp],dtype='d')
        log(self.f,'support',bout=b,rids=[roots[j] for j in pp],u=u.tolist(),bill=bill)
        return dict(phi=phi[pp],x=d[pp],u=u,e=u-pre[pp],rids=np.asarray([roots[j] for j in pp],int))
    def apply(self,ph,ids,mem,s,b,t,chosen=None):
        f,a,q,phi,fields,gs,co,pre,d=self.get(ph,ids,False,mem)
        w=influence(phi,s['phi'],mem.P)
        row=dict(z=d,x=s['x'],pre=pre,u=s['u'],e=s['e'],b=w)
        margin,weights,gain,lr=predict(self.head,row)
        send={k:v>0 for k,v in margin.items()}
        perm=self.rng.permutation(len(a))
        if ph=='blind':
            send.update(matched(co,gs,send['Z'],send['R'],{k+'M':margin[k] for k in ('A','E','N','G')},perm))
        roots=[ids[j] for j in f['at']]
        log(self.f,'app_seal',ph=ph,bout=b,anchor=t,ids=roots,**fields,pre=pre.tolist(),gain=gain.tolist(),
            margins={k:v.tolist() for k,v in margin.items()},send={k:v.tolist() for k,v in send.items()},
            perm=perm.tolist(),retained=chosen)
        # Save enough to replay actual allocation separately from strength and from terminal outcomes.
        np.savez_compressed(R/f'{self.i}_{b}_{ph}.npz',root=roots,support=s['rids'],phi=phi,z=d,x=s['x'],
            pre=pre,u=s['u'],e=s['e'],b=w,E=weights['E'].astype('f'),R=weights['R'].astype('f'))
        whom={v:j for j,v in enumerate(f['at'])};total=Counter();bill=Counter()
        for h,rid in enumerate(ids):
            st=f['ts'][h];S=None if st<0 else path_key(st,f['s0'][h] if st==0 else f['s1'][h])
            op,arr=f['op'][h],f['arr'][h]
            bg=self.path(rid,ph,None,f['ep'][h],op,arr);j=whom.get(h)
            if j is not None:
                assert S is None
                act=self.extra(rid,ph,(1,int(a[j])),op,arr,bg)
                y=utility(bg[0],act[0],f['g'][h])
                for k in ORDER:total[k]+=int(send[k][j])*int(y)
                bill.update(panel_pairs=1,panel_alt_steps=act[1])
            elif S is not None:self.extra(rid,ph,S,op,arr,bg)
        log(self.f,'panel_end',ph=ph,bout=b,sums=dict(total),bill=dict(bill))
        return total
    def run(self):
        bags={s:[r for row in zip(self.ids[s+'_near'],self.ids[s+'_tight']) for r in row] for s in ('buy','try','blind')}
        for b,t in enumerate(C['origins']):
            ids={k:v[b*C[k+'_per_bout']:(b+1)*C[k+'_per_bout']] for k,v in bags.items()}
            mem=self.start_at(t);s=self.buy(ids['buy'],mem,b,t)
            sums=self.apply('try',ids['try'],mem,s,b,t)
            chosen={k:max(arms,key=lambda a:sums[a]) for k,arms in
                    [('all',ORDER),('R_or_A',('A','R')),('R_or_E',('E','R'))]}
            log(self.f,'retain',bout=b,anchor=t,chosen=chosen,try_scores=dict(sums))
            self.apply('blind',ids['blind'],mem,s,b,t,chosen)
        end=dict(i=self.i,world=self.s.world,cost=self.cost);log(self.f,'end',**end);return end

def work(i):
    try:
        torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
        net=learn_model(i)
        with gzip.open(R/f'{i}.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
            end=Study(i,f,net).run()
        save(R/f'{i}.json',end);print('completed',i,end['cost'],flush=True)
    except Exception:
        (R/f'{i}_failure.txt').write_text(traceback.format_exc(),encoding='utf8');raise
def main():
    assert read(prev.R/'exit.json')['complete'];R.mkdir()
    pins={z for z in [Path(__file__),E/'contract.json',E/'MODEL.md',ROOT/'src/rfl_experience_scope_v359/__init__.py',
        prev.R/'exit.json',prev.R/'start.json',prev.E/'run358b.py',v358.E/'run358.py',
        *(prev.R/f'{i}_acquisition.npz' for i in C['sources'])]}
    # Previous start already binds all eight archives and the genuine older weights.
    save(R/'start.json',dict(utc=old.m.utc(),parent=prev.R.relative_to(ROOT).as_posix(),
        pins={z.relative_to(ROOT).as_posix():old.v.digest(z) for z in sorted(pins)}))
    st=time.monotonic();ok=False
    try:
        with ProcessPoolExecutor(max_workers=C['workers']) as pool:
            list(pool.map(history,C['sources']))
            list(pool.map(work,C['sources']))
        ok=True
    finally:
        done=[i for i in C['sources'] if (R/f'{i}.json').exists()];cost=Counter()
        for i in done:cost.update(read(R/f'{i}.json')['cost'])
        ok=ok and done==C['sources'] and cost['episodes']<=C['max_episodes'] and cost['steps']<=C['max_steps']
        save(R/'exit.json',dict(complete=ok,done=done,cost=cost,seconds=time.monotonic()-st,utc=old.m.utc()))
    assert ok
if __name__=='__main__':main()
