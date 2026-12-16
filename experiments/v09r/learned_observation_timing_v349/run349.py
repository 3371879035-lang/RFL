"""Prospective one-advice timing. No branch receives a future frame at its earlier decision."""
from pathlib import Path
import sys,os,json,io,gzip,time,traceback
from dataclasses import replace
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
for e in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[e]='1'
import numpy as np
import torch
E=Path(__file__).resolve().parent;ROOT=E.parents[2];P=E.parent/'reached_feedback_scope_v348'
sys.path.insert(0,str(P));sys.path.insert(0,str(ROOT/'src'))
import run348 as p
from run348 import v,m,log,read,save,npread,compact,legacy_tight
from rfl_reached_feedback_scope_v348 import Learner,embed
from rfl_scoped_contrast_feedback_v347 import utility,option
from rfl_learned_observation_timing_v349 import features,select_goal,nominate,timer_x,Timer
C=read(E/'contract.json');R=E/'run1';BLOCK=C['block'];LAST=C['stages'][-1];AR='AU'
class Port(v.Episode):
    def __init__(self,*args,when=1,move=None):
        super().__init__(*args);self.when=when;self.move=move;self.receipt=None
    def public(self):
        s,_=v.Session.inspect(self);return [list(s.x),s.base]
    def inspect(self):
        item=v.Session.inspect(self)
        if item is None:return None
        at,j=item;b=at.base
        if at.t==self.when and self.move is not None:
            b=self.move;assert b!=at.base
        a=self.drive.act(at.t,at.x,b,self.trace)
        if at.t==self.when:self.receipt=dict(t=at.t,x=list(at.x),k=at.base,b=self.move,submitted=b,executed=a)
        return replace(at,action=a),j
def groups(k,g,rng):
    d=defaultdict(list)
    for j,(a,b) in enumerate(zip(k,g)):d[int(a),int(b)].append(j)
    for key,js in sorted(d.items()):
        rng.shuffle(js)
        for l in range(0,len(js),2):yield key,js[l:l+2]
def choose_group(js,priority,rng):
    alt=max(rng.permutation(js).tolist(),key=lambda j:priority[j]);un=int(rng.choice(js));blind=bool(rng.random()<C['active_blind'])
    A=un if blind else alt;w=(1/len(js))/(C['active_blind']/len(js)+(1-C['active_blind'])*(A==alt))
    return dict(favored=alt,un=un,blind=blind,A=A,U=un,w=w)
def exposed(q,adv):return [int(b) if a>0 else None for b,a in zip(q,adv)]
def snapshot(net,p):np.savez_compressed(p,**{k:x.detach().numpy() for k,x in net.state_dict().items()})
def load(net,file):net.load_state_dict({k:torch.from_numpy(x) for k,x in npread(file).items()})
def playkey(t,b):return None if b is None else (int(t),int(b))
class Study(p.Study):
    def __init__(self,i,f):
        super().__init__(i,io.StringIO());assert not self.cost
        self.f=f;self.seed=C['seed']+i;s=self.s;s.seed=self.seed;s.arena=v.ChangingArena(self.seed);s.arena.set_world(s.world);s.modes={};self.ids={}
        for j,(phase,(off,n)) in enumerate(C['banks'].items()):
            rr=[r for tup in zip(*[s.arena.allocate(off+h*C['stride'],n,zone) for h,zone in enumerate(C['zones'])]) for r in tup]
            self.ids[phase]=rr;s.modes.update(zip(rr,m.old.prev.prev.old.old.prev.slots(self.seed*53+137*j,len(rr)),strict=True))
            shift=(rr if phase.endswith('_tight') else rr[C['actor_near']:] if phase=='actors' else rr[C['timing_near']:] if phase=='timing' else [])
            for r in shift:s.arena.specs[r]=legacy_tight(s.arena.specs[r])
        self.proposers={a:Learner(view,self.seed,C['lr']) for a,view in [('N','O'),('W','S'),('D','O')]}
        self.timers={a:Timer(self.seed,C['lr']) for a in AR};self.bill={a:Counter() for a in AR}
        self.practice_rng=np.random.default_rng(self.seed*43+1);self.ask_rng=np.random.default_rng(self.seed*43+2);self.yoke_rng=np.random.default_rng(self.seed*43+3)
        log(f,'origin',i=i,world=s.world,seed=self.seed,K347=self.kept347,K346=self.legacy,older=self.inc,
            actor_params=sum(t.numel() for t in self.proposers['N'].net.parameters()),timer_params=sum(t.numel() for t in self.timers['A'].net.parameters()))
    def charge(self,n,lanes=AR):
        for a in lanes:self.bill[a].update(episodes=1,steps=n)
    def open(self,rr):
        pp=[Port(*self.native_args(r)) for r in rr];op=[a.public() for a in pp];k=np.array([v[1] for v in op])
        x=np.stack([features(s,a,s,a) for s,a in op]);h,p0=embed(self.q0.net,x);g=select_goal(p0)
        return pp,op,k,x,h,p0,g
    def reached(self,pp,op):
        for e in pp:e.step()
        obs=[a.public() for a in pp];k=np.array([v[1] for v in obs])
        X=np.stack([features(x,b,y,c) for (x,b),(y,c) in zip(op,obs)])
        return obs,k,X
    def path(self,r,phase,key,ep,op,arr):
        end=ep.finish();tr=compact(end);p0=ep.receipt
        assert [tr[0][0],tr[0][1]]==op and (ep.when==0 and key is not None or [tr[1][0],tr[1][1]]==arr)
        log(self.f,'path',ph=phase,r=r,slot=None if key is None else list(key),rc=p0,tr=tr,z=end.result)
        n=len(tr);self.cost.update(episodes=1,steps=n)
        return end.result,n,tr
    def extra(self,r,phase,key,op,arr,base):
        t,b=key;e=Port(*self.native_args(r),when=t,move=b)
        y,n,tr=self.path(r,phase,key,e,op,arr)
        if t:assert tr[:t]==base[2][:t]
        return y,n,tr
    def actor_block(self,phase,rr,full,tag):
        sessions,op,ko,x,h,p0,g=self.open(rr)
        bnow=[[b for b in range(4) if b!=k] if full else [int((k+self.practice_rng.integers(1,4))%4)] for k in ko]
        log(self.f,'actor_start',ph=phase,ids=rr,open=op,early=bnow,step=tag)
        obs,k,X=self.reached(sessions,op)
        blate=[[b for b in range(4) if b!=k0] if full else [int((k0+self.practice_rng.integers(1,4))%4)] for k0 in k]
        log(self.f,'actor_reached',ph=phase,arrived=obs,late=blate,step=tag)
        Z=[];YN=np.full((len(rr),4),-1,int);YW=YN.copy()
        for j,r in enumerate(rr):
            z,n,tr=self.path(r,phase,None,sessions[j],op[j],obs[j]);ref=(z,n,tr);Z.append(z);self.charge(n)
            for t,opts,tbl in [(0,bnow[j],YN),(1,blate[j],YW)]:
                for b in opts:
                    y,q,_=self.extra(r,phase,(t,b),op[j],obs[j],ref);tbl[j,b]=y;self.charge(q)
        losses={}
        for a,n in self.proposers.items():
            Y=YN if a=='N' else YW;n.add(x if a=='N' else X,h,p0,Z,Y,(Y>=0).astype(float))
            losses[a]=n.fit(C['warm_actor_steps'] if full else C['actor_steps'],C['batch'])
        log(self.f,'actor_fit',ph=phase,step=tag,bill=self.bill,loss=losses)
    def actors(self):
        self.actor_block('memory',self.ids['memory'],True,0);rr=self.ids['actors']
        for j in range(0,len(rr),BLOCK):self.actor_block('actors',rr[j:j+BLOCK],False,j+BLOCK)
        for a,n in self.proposers.items():snapshot(n.net,R/f'{self.i}_actor_{a}.npz')
        for a,n in self.timers.items():snapshot(n.net,R/f'{self.i}_{a}_0.npz')
        log(self.f,'frozen_actors',bill=self.bill)
    def timing_block(self,ids,end):
        eps,op,ko,x,h,p0,g=self.open(ids);b,q,adv=nominate(self.proposers['N'],x,h,p0,ko,g)
        xx=timer_x(x,h,g,b,q);_,val,_=self.timers['A'].guess(xx)
        pairs=[];use={a:{} for a in AR}
        for (k0,g0),j in groups(ko,g,self.ask_rng):
            row=choose_group(j,val,self.ask_rng);pairs.append(dict(topic=[k0,g0],pool=j,priority=val[j].tolist(),**row))
            for a in AR:use[a][row[a]]=row['w'] if a=='A' else 1.
        log(self.f,'timing_seal',ids=ids,step=end,open=op,g=g.tolist(),now=b.tolist(),groups=pairs)
        obs,k,X=self.reached(eps,op)
        yes=list(sorted(set(use['A'])|set(use['U'])));W=[None]*len(ids)
        if yes:
            j=np.asarray(yes);bw,_,a0=nominate(self.proposers['W'],X[j],h[j],p0[j],k[j],g[j])
            for t,b0 in zip(yes,exposed(bw,a0)):W[t]=b0
        log(self.f,'timing_reached',step=end,arrived=obs,wait=W)
        z=[];t={a:np.full((len(ids),2),-1,int) for a in AR};w={a:np.zeros(len(ids)) for a in AR}
        for j,r in enumerate(ids):
            Z,n,tr=self.path(r,'timing',None,eps[j],op[j],obs[j]);base=(Z,n,tr);z.append(Z);self.charge(n)
            if j not in use['A'] and j not in use['U']:continue
            now=self.extra(r,'timing',(0,int(b[j])),op[j],obs[j],base);late=base if W[j] is None else self.extra(r,'timing',(1,W[j]),op[j],obs[j],base)
            a0=utility(Z,now[0],int(g[j]));a1=utility(Z,late[0],int(g[j]))
            for a in AR:
                if j in use[a]:
                    self.charge(now[1],a);self.charge(late[1],a);t[a][j]=[a0+1,a1+1];w[a][j]=use[a][j]
        loss={}
        for a,n in self.timers.items():
            n.add(xx,p0,z,t[a],w[a]);loss[a]=n.fit(C['timer_steps'],C['batch'])
            if end in C['stages']:snapshot(n.net,R/f'{self.i}_{a}_{end}.npz')
        log(self.f,'timing_fit',step=end,loss=loss,bill=self.bill)
    def evaluate(self,kind):
        ts={a:0 for a in ('B','K',*AR)}
        for tier in ('near','tight'):
            phase=kind+'_'+tier;ids=self.ids[phase];held=kind=='held'
            eps,op,ko,x,h,p0,g=self.open(ids);now,q,adv=nominate(self.proposers['N'],x,h,p0,ko,g);early=exposed(now,adv)
            legacy_code=self.early_choices([dict(ko=a) for s,a in op],x);K=[option(c)[0] for c in legacy_code]
            xx=timer_x(x,h,g,now,q);schedules={}
            for j in C['stages'] if held else (LAST,):
                for a in AR:
                    n=Timer(self.seed,C['lr']);load(n.net,R/f'{self.i}_{a}_{j}.npz')
                    d,_,_=n.guess(xx);schedules[a+str(j)]=d.tolist()
            if held:
                yoke=schedules['A'+str(LAST)].copy();by=defaultdict(list)
                for j,(k,g0) in enumerate(zip(ko,g)):by[int(k),int(g0)].append(j)
                for st,j in sorted(by.items()):
                    perms=self.yoke_rng.permutation([yoke[l] for l in j]).tolist()
                    for k0,d in zip(j,perms):yoke[k0]=d
                schedules['M']=yoke
            log(self.f,'early_seal',ph=phase,ids=ids,open=op,g=g.tolist(),N=now.tolist(),E=early,K=K,schedule=schedules)
            obs,k,X=self.reached(eps,op)
            bw,_,dw=nominate(self.proposers['W'],X,h,p0,k,g);bd,_,dd=nominate(self.proposers['D'],X,h,p0,k,g)
            W=exposed(bw,dw);D=exposed(bd,dd)
            log(self.f,'wait_seal',ph=phase,arrived=obs,W=W,D=D)
            for j,r in enumerate(ids):
                base=self.path(r,phase,None,eps[j],op[j],obs[j]);raw={None:base};Z=base[0]
                keys={playkey(0,now[j]),playkey(1,W[j]),playkey(1,D[j]),playkey(0,K[j])}-{None}
                if held and j%C['oracle_stride']==0:
                    keys.update((t,b) for t,k0 in [(0,ko[j]),(1,k[j])] for b in range(4) if b!=k0)
                for key in sorted(keys):raw[key]=self.extra(r,phase,key,op[j],obs[j],base)
                if not held:
                    Kpath=raw[playkey(0,K[j])];ts['K']+=utility(Z,Kpath[0],int(g[j]))
                    for a in AR:
                        d=schedules[a+str(LAST)][j];key=None if d==0 else playkey(0,now[j]) if d==1 else playkey(1,W[j])
                        y,n,_=raw[key];ts[a]+=utility(Z,y,int(g[j]))
                        for price in (n,base[1],Kpath[1]):self.charge(price,a)
        if kind=='validation':
            self.keep={a:max(('K','B',a),key=ts.get) for a in AR};log(self.f,'keep',values=ts,keep=self.keep)
    def run(self):
        self.actors();rr=self.ids['timing']
        for j in range(0,len(rr),BLOCK):self.timing_block(rr[j:j+BLOCK],j+BLOCK)
        self.evaluate('validation');self.evaluate('held')
        assert self.bill['A']['episodes']==self.bill['U']['episodes']
        o=dict(i=self.i,world=self.s.world,keep=self.keep,bill=self.bill,cost=self.cost);log(self.f,'end',**o)
        return o
def work(i):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    try:
        with gzip.open(R/f'{i}.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:r=Study(i,f).run()
        save(R/f'{i}.json',r);print(i,r['cost'],flush=True);return i
    except Exception:
        (R/f'{i}_failure.txt').write_text(traceback.format_exc(),encoding='utf8');raise
def main():
    assert read(p.R/'exit.json')['complete'];R.mkdir();st=time.monotonic()
    pins=[Path(__file__),E/'MODEL.md',E/'contract.json',ROOT/'src/rfl_learned_observation_timing_v349/__init__.py',*(ROOT/q for q in read(p.R/'start.json')['pins']),p.R/'exit.json']
    save(R/'start.json',dict(utc=m.utc(),pins={path.relative_to(ROOT).as_posix():v.digest(path) for path in pins}))
    ok=False
    try:
        with ProcessPoolExecutor(max_workers=C['workers']) as pool:list(pool.map(work,C['sources']))
        ok=True
    finally:
        ids=[i for i in C['sources'] if (R/f'{i}.json').exists()];cost=Counter()
        for i in ids:cost.update(read(R/f'{i}.json')['cost'])
        ok=ok and ids==C['sources'] and cost['episodes']<=C['max_episodes'] and cost['steps']<=C['max_steps']
        save(R/'exit.json',dict(complete=ok,done=ids,cost=cost,utc=m.utc(),seconds=time.monotonic()-st))
        if ids==C['sources']:assert ok
if __name__=='__main__':main()
