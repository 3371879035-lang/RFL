from model451 import *
import argparse,ctypes,time,traceback,gzip,json
from datetime import datetime,timezone
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
PLAYER=LEGACY=None
def pack(rows,out,prefix):
    if not rows:return
    x,a,u,v=zip(*rows)
    out[prefix+'X']=np.asarray(x,'f2');out[prefix+'B']=np.asarray(a,'f4')
    out[prefix+'T']=np.column_stack([u,v]).astype('f4')
def work(args):
    global PLAYER,LEGACY
    part,i,win,path,snapshot,n,deadline=args
    folder=Path(path); ct=Counter();src=Source(i,part,folder)
    if PLAYER is None:PLAYER=p.Agent('learned');LEGACY=p.load_value(OLD,279)
    ck=torch.load(snapshot,map_location='cpu',weights_only=True);net=Net();net.load_state_dict(ck['model']);net.eval()
    rng=np.random.default_rng(SEED+win*17011+i*13981+int(part.startswith('smoke'))*9973)
    teaching='train' in part;nr=[];qr=[];pr=[];roots=[];bl=[];outs={}
    raw=folder/f'raw_{i}.jsonl.gz'
    with gzip.open(raw,'xt',encoding='utf-8',compresslevel=1) as f:
        def note(k,v):f.write(p.enc([k,v])+'\n')
        for srcrow,boards in src.cases(win,n,ct,deadline):
            note('source',srcrow);pairs,_=p.old.inherited(srcrow,boards,src.stuff,note,ct)
            for b,(j,line) in enumerate(pairs):
                v=line[1]
                if not v['g']:continue
                root=int(srcrow['root']);roots.append(root);ct['cases']+=1
                g=p.Plant(j,srcrow,v['F']);F=g.F;X=np.asarray(v['X'],'f4');A=p.feat(g.rules,F,g.old,g.legal,g.g)
                H=PLAYER.begin(X,A,F,g.legal);desk=p.Desk(g,H,(X-PLAYER.bank['mx'])/PLAYER.bank['sx'],A,note,ct)
                agent=Policy(desk,LEGACY,net,ck['price'],note);note('public451',[root,b,F,v['X'],A,g.legal])
                if teaching:
                    a,e,dual=train_case(agent,rng);nr+=a;qr+=e
                    if dual is not None:pr.append(dual)
                else:
                    pol,y,z,fc=blind_case(agent);bl.append((root,b,srcrow['k'],F,8*win+i,pol,y,z,fc))
                note('end_case',[root,b])
    if teaching:
        pack(nr,outs,'n');pack(qr,outs,'q');outs['dual']=np.array(pr,'f4');outs['rt']=np.array(roots,'i8')
        ct['nomination_labels']=len(nr);ct['confirmation_positive']=sum(int(z[2]) for z in nr);ct['question_pairs']=len(qr)
        ct['paireffect_positive']=sum(z[2]>0 for z in qr);ct['paireffect_negative']=sum(z[2]<0 for z in qr)
    elif bl: outs=dict(zip(['rt','branch','kind','F','group','policy','future','evidence','forecast'],map(np.stack,zip(*bl))))
    dest=folder/f'data_{i}.npz';np.savez_compressed(dest,**outs)
    return dict(i=i,win=win,file=dest.name,data=p.dig(dest),raw=p.dig(raw),counts=dict(ct))
class Replay:
    def __init__(self,seed):self.rng=np.random.default_rng(seed);self.b={}
    def add(self,d):
        for k in 'nq':
            if k+'X' not in d:continue
            x,a,y=[d[k+t] for t in 'XBT'];priority=self.rng.random(len(x))
            if k in self.b:
                ox,oa,oy,op=self.b[k];x=np.concatenate([ox,x]);a=np.concatenate([oa,a]);y=np.concatenate([oy,y]);priority=np.r_[op,priority]
            idx=np.argpartition(priority,60000)[:60000] if len(x)>60000 else slice(None)
            self.b[k]=(x[idx],a[idx],y[idx],priority[idx])
    def batch(self,d,k,buf):
        x,a,y=(self.b[k][:3] if buf or k+'X' not in d else tuple(d[k+t] for t in 'XBT'))
        ii=self.rng.integers(len(y),size=192);return tf(x[ii]),tf(a[ii]),tf(y[ii])
def fit(net,opt,rep,d,n,until):
    used=0;losses=[];net.train()
    for i in range(n):
        if time.monotonic()>=until:break
        x,a,y=rep.batch(d,'n',i%2==1);out=net(x,a);m=y[:,0]
        acc=fn.binary_cross_entropy_with_logits(out[:,0],m)
        conditional=(m*(out[:,1]-y[:,1]).square()).sum()/m.sum().clamp_min(1)
        if 'q' in rep.b:
            x,b,z=rep.batch(d,'q',i%2==1);qq=net(x,b)
            value=(qq[:,2]-z[:,0]).square().mean();cost=(qq[:,3]-z[:,1]).square().mean()
        else:value=cost=0.
        loss=acc+conditional+value+cost
        opt.zero_grad(set_to_none=True);loss.backward();opt.step();used+=1
        if i%35==0:losses.append(float(loss.detach()))
    net.eval();return used,(float(np.mean(losses)) if losses else None)
def gather(folder,records):
    all={}
    for r in records:
        f=folder/r['file']
        assert p.dig(f)==r['data']
        with np.load(f,allow_pickle=False) as z:
            for k in z:all.setdefault(k,[]).append(z[k])
    return {k:np.concatenate(v) for k,v in all.items()}
def stamp(folder,phase,**kw):
    val={'phase':phase,'utc':datetime.now(timezone.utc).isoformat(timespec='seconds'),'pid':os.getpid(),**kw}
    tmp=folder/'status.next';tmp.write_text(p.enc(val),encoding='utf8');tmp.replace(folder/'status.json')
    with (folder/'events.jsonl').open('a',encoding='utf8') as f:f.write(p.enc(val)+'\n')
    print(p.enc(val),flush=True)
def newdir(root,name):
    d=root/name;(d/'world').mkdir(parents=True);return d
def run(o,smoke):
    o.mkdir();budget=1800 if not smoke else 0;workers=8 if not smoke else 2
    assert p.dig(OLD)==p.rd(OLD.parents[1]/'training.json')['model_hash']
    lock=dict(seconds=budget,workers=workers,seed=SEED,starts=START,smoke=smoke,arms=ARMS,old_head=p.dig(OLD),
        code={z:p.dig(HERE/z) for z in ('PROTOCOL.md','model451.py','train451.py','report451.py')},
        inherited={'practice450.py':p.dig(V450/'practice450.py'),'arena449.py':p.dig(p.BASE/'arena449.py'),'net449.py':p.dig(p.BASE/'net449.py'),'learned/model.pt':p.dig(p.BASE/'learned'/'model.pt'),'learned/bank.npz':p.dig(p.BASE/'learned'/'bank.npz')})
    p.wr(o/'contract.json',lock);(o/'ck').mkdir()
    torch.manual_seed(SEED);rep=Replay(SEED+1);net=Net();opt=torch.optim.AdamW(net.parameters(),lr=.0004)
    price=0.;steps=0;cp=o/'ck'/'initial.pt';save(cp,net,price,steps);roots=set();count=Counter();wave=0
    assert len(ARMS)==len(set(ARMS));awake=os.name=='nt' and not smoke
    try:
        if awake:ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        t=time.monotonic();end=(float('inf') if smoke else t+budget)
        stamp(o,'training',budget_seconds=budget,workers=workers,parameters=sum(a.numel() for a in net.parameters()),checkpoint=cp.name)
        with ProcessPoolExecutor(workers) as pool:
            while (smoke and wave<1) or (not smoke and time.monotonic()<end-35):
                d=newdir(o,f'train_{wave:04d}')
                rec=list(pool.map(work,[('smoke_train' if smoke else 'train',i,wave,str(d),str(cp),8 if smoke else 18,end-15) for i in range(workers)]))
                dd=gather(d,rec)
                for v in rec:count.update(v['counts'])
                rt=set(map(int,dd['rt']));assert not (rt & roots);roots|=rt
                if 'nX' in dd:
                    rep.add(dd);added,loss=fit(net,opt,rep,dd,5 if smoke else 160,end);steps+=added
                    excess=float(dd['dual'].mean()) if len(dd['dual']) else 0.
                    price=max(0.,price+.02*excess)
                else:added=0;loss=None;excess=None
                p.wr(d/'manifest.json',dict(shards=rec,pre_model=p.dig(cp),excess_fraction=excess,step_delta=added,loss=loss))
                wave+=1;cp=o/'ck'/f'w{wave:04d}.pt';save(cp,net,price,steps)
                stamp(o,'training',waves=wave,seconds=round(time.monotonic()-t,2),steps=steps,training_roots=len(roots),counts=dict(count),price=price,checkpoint=cp.name)
            if not smoke:
                assert 'n' in rep.b and 'q' in rep.b
                for g in opt.param_groups:g['lr']*=.3
                # Only the short remainder goes to replay; time for field evaluation is separate.
                added,_=fit(net,opt,rep,{},10**7,end);steps+=added
            duration=time.monotonic()-t;final=o/'ck'/'final.pt';save(final,net,price,steps)
            tr=dict(seconds=duration,steps=steps,price=price,roots=len(roots),waves=wave,counts=dict(count),sha256=p.dig(final))
            p.wr(o/'training.json',tr);stamp(o,'blind',training=tr)
            zs=[];br=set(); allcases=set();records=[]
            for win in range(1 if smoke else 6):
                d=newdir(o,f'blind_{win:02d}')
                rec=list(pool.map(work,[('smoke_blind' if smoke else 'blind',i,win,str(d),str(final),8 if smoke else 20,float('inf')) for i in range(workers)]));p.wr(d/'manifest.json',rec);records+=rec
                dd=gather(d,rec);zs.append(dd);rt=set(map(int,dd['rt']));assert not rt & (roots|br);br|=rt
                ids=list(zip(map(int,dd['rt']),dd['kind'].tolist(),map(int,dd['branch'])));assert len(set(ids))==len(ids) and not allcases.intersection(ids);allcases.update(ids)
                stamp(o,'blind',windows=win+1,evaluation_roots=len(br),cases=len(allcases),training_steps=steps)
            dd={k:np.concatenate([z[k] for z in zs]) for k in zs[0]}
            from report451 import report
            result=report(o,dd,tr);stamp(o,'finished',roots=len(br),cases=len(allcases),training_steps=steps,summary=result['comparisons']['full-ordinary'])
    except BaseException:
        stamp(o,'failed',detail=traceback.format_exc());raise
    finally:
        if awake:ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('out',type=Path);a.add_argument('--smoke',action='store_true');v=a.parse_args();run(v.out.resolve(),v.smoke)
