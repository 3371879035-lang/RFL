"""V450 local training job. Training clock and untouched post-training field are separate."""
from practice450 import *
import argparse, ctypes, itertools, traceback
from datetime import datetime, timezone

def utc():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')

def atomic(p,d):
    t=p.with_suffix('.next')
    t.write_text(enc(d)+'\n',encoding='utf8')
    t.replace(p)

def emit(o,status,event,**x):
    ev=dict(utc=utc(),event=event,**x)
    status.update(ev)
    with (o/'events.jsonl').open('a',encoding='utf8') as f:f.write(enc(ev)+'\n')
    atomic(o/'status.json',status)
    print(enc(ev),flush=True)

def read_npz(path):
    with np.load(path,allow_pickle=False) as z:return dict(z)

def load_parts(o,records):
    data=[]
    for r in records:
        path=o/r['name']
        if dig(path)!=r['data']:raise RuntimeError(f'corrupt shard: {path}')
        d=read_npz(path)
        if d:data.append(d)
    return {k:np.concatenate([d[k] for d in data]) for k in data[0]} if data else {}

class Replay:
    def __init__(self,rng,cap=130000):
        self.rng=rng;self.cap=cap;self.x=None
    def add(self,d):
        x=d['x'];y=d['y'];pr=self.rng.random(len(y))
        if self.x is not None:
            x=np.concatenate((self.x,x));y=np.r_[self.y,y];pr=np.r_[self.pr,pr]
        ii=np.argpartition(pr,self.cap)[:self.cap] if len(pr)>self.cap else slice(None)
        self.x=x[ii];self.y=y[ii];self.pr=pr[ii]
        self.event=np.flatnonzero(self.y!=0)
    def sample(self,n,event):
        rng=self.rng;L=len(self.y);i=rng.integers(L,size=n)
        if event and len(self.event):
            m=n//3;p=m/n;v=len(self.event)/L
            i[:m]=rng.choice(self.event,m,replace=True);w=1/(1-p+p*(self.y[i]!=0)/v)
        else:w=np.ones(n)
        return tf(self.x[i]),tf(self.y[i]),tf(w)

def fit_counted(net,opt,replay,rng,n,until,fresh=None):
    # Bounded small inner chunks preserve exact counts even at the deadline.
    losses=[];net.train();steps=0
    for i in range(n):
        if time.monotonic()>=until:break
        if fresh is not None and i%2==0:
            jj=rng.integers(len(fresh['y']),size=128);x,y,weights=tf(fresh['x'][jj]),tf(fresh['y'][jj]),torch.ones(128)
        else:x,y,weights=replay.sample(128,True)
        pred=net(x);cat=1+(y>0).long()-(y<0).long()
        sign=(weights*fn.cross_entropy(pred[:,:3],cat,reduction='none')).mean()
        v=pred[:,3:].gather(1,(cat==2).long()[:,None]).squeeze(1)
        nz=weights*(cat!=1)
        mag=(nz*fn.binary_cross_entropy_with_logits(v,y.abs()/2,reduction='none')).sum()/nz.sum().clamp(min=1.e-8)
        loss=sign+.22*mag;opt.zero_grad(set_to_none=True);loss.backward();opt.step();steps+=1
        if i%40==0:losses.append(float(loss.detach()))
    net.eval()
    return steps,losses

def checkpoint(o,name,head,opt,step,elapsed,examples):
    p=o/'checkpoints'/(name+'.pt')
    with p.open('xb') as f:
        torch.save(dict(model=head.state_dict(),optimizer=opt.state_dict(),steps=step,width=head.width,
                        seconds=elapsed,labels=examples),f)
    return str(p)

def clumps(x):
    _,idx=np.unique(x,return_inverse=True);return idx

def ci(d,rt,group=None,repeat=3500):
    u=clumps(rt);weight=1/np.bincount(u)[u]
    g=u if group is None else clumps(group)
    Z=np.bincount(g,weights=d*weight);W=np.bincount(g,weights=weight)
    r=np.random.default_rng(SEED+509);parts=[]
    for i in range(0,repeat,128):
        draw=r.integers(len(W),size=(min(128,repeat-i),len(W)))
        parts.extend(Z[draw].sum(1)/W[draw].sum(1))
    return [float(Z.sum()/W.sum()),*np.quantile(parts,[.025,.975]).tolist()]

def summarise(out,data,arms,last,ntrain):
    rt=data['rt'];B=len(rt);F=data['F'];group=data['group'];roots=set(map(int,rt))
    if roots & ntrain:raise RuntimeError('training root carried into final comparison')
    pol=data['result'];y=data['Y'].mean(-1);cost=pol[:,:,2];z=y*(1-cost/BUD)
    result={}
    pairs=[('self_'+last,'ordinary_'+last),('self_'+last,'same_count'),('self_'+last,'v449'),
           ('self_'+last,'no_extra'),('self_'+last,'terminal_only'),('self_'+last,'unread')]
    pairs += [(n,'ordinary_'+n[5:]) for n in arms if n.startswith('self_') and n!='self_'+last]
    for j,arm in enumerate(arms):
        chosen=pol[:,j,1];q=pol[:,j,3];v=y[:,j];kept=chosen!=F
        result[arm]=dict(windows=len(set(group)),total_cases=B,area_x1000=ci(1000*z[:,j],rt),
                         later_x1000=ci(1000*v,rt),cost=ci(cost[:,j],rt),
                         scout_012=np.bincount(q,minlength=3).tolist(),
                         confirmed_01234=np.bincount(pol[:,j,4],minlength=5).tolist(),
                         changed_nomination_after_paid_evidence=int(pol[:,j,5].sum()),
                         decisive_paid=int(pol[:,j,6].sum()),deployed=int(kept.sum()),
                         adopted_better_tied_worse=[int((kept & f).sum()) for f in (v>0,v==0,v<0)])
    effects=[]
    for a,b in pairs:
        i,j=arms.index(a),arms.index(b);du=1000*(z[:,i]-z[:,j]);df=y[:,i]-y[:,j];move=pol[:,i,1]!=pol[:,j,1]
        effects.append(dict(left=a,right=b,area_x1000=ci(du,rt),panel_cluster_area_x1000=ci(du,rt,group),
                            later_x1000=ci(1000*df,rt),cost=ci(cost[:,i]-cost[:,j],rt),
                            nominee_different=int((pol[:,i,0]!=pol[:,j,0]).sum()),
                            action_different=int(move.sum()),later_better_tied_worse=[int((move&f).sum()) for f in (df>0,df==0,df<0)]))
    rpt=dict(cases=B,roots=len(roots),clusters=len(set(group)),training_overlap=0,by_source={k:int((data['k']==k).sum()) for k in 'UT'},arms=result,contrasts=effects)
    wr(out/'result.json',rpt)
    md=['# V450｜冻结后盲场结果','数据按起点等权。放大 ×1000 的净效用不是胜率。95%区间为配对重采样描述区间。',f'到达起点 {len(roots)}、适用局面 {B}、分片×窗 {len(set(group))}；与训练根交叉 0。',
        '', '|方法|252步净后果×1000|步费|额外试验0/1/2次数|实际采用后优/平/劣|','|---|---:|---:|---:|---:|']
    def show(v):return '%.3f [%.3f, %.3f]'%tuple(v)
    def cnt(v):return '/'.join(map(str,v))
    for k,a in result.items():md.append(f"|{k}|{show(a['area_x1000'])}|{show(a['cost'])}|{cnt(a['scout_012'])}|{cnt(a['adopted_better_tied_worse'])}|")
    md+=['','|同案比较（左−右）|净后果×1000|按分片×窗的区间|真改法不同|其中优／平／劣|','|---|---:|---:|---:|---:|']
    for a in effects:md.append(f"|{a['left']} − {a['right']}|{show(a['area_x1000'])}|{show(a['panel_cluster_area_x1000'])}|{a['action_different']}|{cnt(a['later_better_tied_worse'])}|")
    (out/'RESULTS.md').write_text('\n'.join(md)+'\n',encoding='utf8')
    return rpt

def run(args,o):
    smoke=args.smoke;part='smoke_train' if smoke else 'train';status=dict(pid=os.getpid(),phase='initializing')
    cfg=dict(hours=args.hours,workers=args.workers,seed=SEED,source_roots=ROOTS,panel_training_arrivals=20,
             field_windows=6,field_arrivals=20,estimate_future=16,blind_future=32,trial_cap=BUD,
             engine=str(BASE),smoke=smoke,python=sys.executable,code={f:dig(HERE/f) for f in ('PROTOCOL.md','practice450.py','run450.py')},
             start_model={f:dig(BASE/f) for f in ('arena449.py','net449.py','learned/lock.json','learned/model.pt','learned/bank.npz')})
    wr(o/'contract.json',cfg);(o/'checkpoints').mkdir();(o/'world').mkdir();(o/'waves').mkdir()
    awake=os.name=='nt' and not smoke
    if awake:ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        agent=Agent('learned');torch.set_num_threads(2);torch.manual_seed(SEED)
        net=ValueNet(feature_width(agent));op=torch.optim.AdamW(net.parameters(),lr=.00045,weight_decay=.0008)
        rng=np.random.default_rng(SEED+110);mem=Replay(rng);steps=0;roots=set();counts=Counter();now=None;snapshots=[]
        start=time.monotonic();end=start+args.hours*3600;window=0;settags=['h03_5','h07','h10_5']
        status.update(phase='training',started_utc=utc(),budget_seconds=args.hours*3600)
        emit(o,status,'training_started',parameters=sum(q.numel() for q in net.parameters()),
             workers=args.workers,source='native local simulation',first_checkpoint='v449')
        with ProcessPoolExecutor(args.workers) as pool:
            for win in itertools.count():
                if smoke and win>=1:break
                if not smoke and win>0 and time.monotonic()>=end-25:break
                o1=o/'waves'/f'{win:04d}';o1.mkdir();(o1/'world').mkdir()
                rec=list(pool.map(worker,[(part,str(o1),i,win,7 if smoke else 20,[('current',now)],
                                           float('inf') if smoke else end-14) for i in range(args.workers)]))
                d=load_parts(o1,rec)
                if d:
                    rt=set(map(int,d['rt']))
                    if rt & roots:raise RuntimeError('same training start in two waves')
                    roots.update(rt)
                    with torch.inference_mode():before=net.gain(d['x'].astype('f4')) if now else np.zeros(len(d['y']))
                    mem.add(d);s0,loss=fit_counted(net,op,mem,rng,40 if smoke else 300,
                                                   float('inf') if smoke else end,d)
                    steps+=s0
                    now=checkpoint(o,f'w{win:04d}',net,op,steps,time.monotonic()-start,len(mem.y))
                    for m in rec:counts.update(m['counts'])
                    passed=time.monotonic()-start;window=win+1
                    note=dict(wave=win,shards=rec,roots=len(rt),labels=len(d['y']),nonzero=int(np.count_nonzero(d['y'])),
                              prequential_mae=float(np.mean(np.abs(before-d['y']))),zero_predictor_mae=float(np.mean(np.abs(d['y']))),
                              last_loss=loss[-1] if loss else None,steps=s0,model=now,model_hash=dig(Path(now)))
                    wr(o1/'wave.json',note)
                    while len(snapshots)<len(settags) and passed>=(len(snapshots)+1)*args.hours*900 and not smoke:
                        snapshots.append((settags[len(snapshots)],now,passed,steps))
                    emit(o,status,'wave_completed',waves=window,elapsed_training_seconds=passed,training_roots=len(roots),
                         optimizer_steps=steps,training_counts=dict(counts),checkpoint=now,recent=note['last_loss'],
                         snapshots=snapshots)
                else:
                    for m in rec:counts.update(m['counts'])
                    wr(o1/'wave.json',dict(wave=win,shards=rec,labels=0))
            if now is None:raise RuntimeError('training produced no completed batch')
            if not smoke:
                # Finish on real optimizer updates while no more roots can be admitted.
                for group in op.param_groups:group['lr']*=.3
                s0,_=fit_counted(net,op,mem,rng,100000,end)
                steps+=s0
            elapsed=time.monotonic()-start
            final=checkpoint(o,'final',net,op,steps,elapsed,len(mem.y))
            last='h14' if not smoke else 'smoke'
            snapshots.append((last,final,elapsed,steps))
            wr(o/'training.json',dict(utc=utc(),seconds=elapsed,waves=window,roots=len(roots),counts=dict(counts),
                                      steps=steps,snapshots=snapshots,model_hash=dig(Path(final))))
            emit(o,status,'training_finished',phase='evaluation',elapsed_training_seconds=elapsed,optimizer_steps=steps,
                 training_counts=dict(counts),snapshots=snapshots,checkpoint=final)
            dst=o/'blind';dst.mkdir();(dst/'world').mkdir();until=float('inf');readouts=[]
            ckpts=[(k,p) for k,p,_,_ in snapshots]
            for win in range(1 if smoke else 6):
                r=list(pool.map(worker,[(('smoke_blind' if smoke else 'blind'),str(dst),i,win,
                                         7 if smoke else 20,ckpts,until) for i in range(args.workers)]))
                readouts.extend(r);wr(dst/f'window_{win}.json',r)
                emit(o,status,'blind_window_completed',completed_blind_windows=win+1,blind_cases=sum(q['counts'].get('cases',0) for q in readouts))
            fd=load_parts(dst,readouts);arms=next(e['arms'] for e in readouts if e['arms']);rs=summarise(o,fd,arms,last,roots)
            emit(o,status,'finished',phase='done',result=str(o/'result.json'),cases=rs['cases'],evaluation_roots=rs['roots'],
                 primary=rs['contrasts'][0])
    except BaseException:
        emit(o,status,'failed',phase='failed',error=traceback.format_exc())
        raise
    finally:
        if awake:ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);p.add_argument('--hours',type=float,default=14.)
    p.add_argument('--workers',type=int,default=8);p.add_argument('--smoke',action='store_true')
    a=p.parse_args();out=a.out.resolve();out.mkdir(exist_ok=False,parents=False)
    run(a,out)
