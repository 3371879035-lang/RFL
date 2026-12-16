from arena387 import *
from pathlib import Path
import argparse,multiprocessing as mp,time,traceback
def worker(i,cfg,r,old,ch):
    try:
        B.setup_cpu();s=Study(i,cfg,r);s.boot();ch.send(('ready',i))
        while True:
            tag,j=ch.recv()
            if tag=='snapshot':
                s.freeze(f'practice_at_{j}s_');ch.send(('snap',i));continue
            if tag=='practice':
                v,_=s.block(tag,j);ch.send(('wave',v));continue
            assert tag=='assess';s.freeze();a,sc=s.block('trial',0);s.use387={(k,r):(r=='current' or sc[k][r]>max(0,sc[k]['current'])) for k in K for r in ROLES};save(s.d/'adopt.json',{k+'_'+r:v for (k,r),v in s.use387.items()})
            b=Counter()
            for j in range(cfg['blind_panels']):b.update(s.block('blind',j)[0])
            ch.send(('done',(a,b)));break
    except BaseException:
        msg=traceback.format_exc();(r/f'failure_{i}.txt').write_text(msg,encoding='utf8');ch.send(('error',msg));raise
    finally:ch.close()
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--wire',action='store_true');parser.add_argument('--out');a=parser.parse_args();cfg=dict(C);old=D5/'run2'
    if a.wire:cfg.update(seed=38790013,lottery=38793281,phases=dict(practice=240,trial=240,blind=240),starts=dict(practice=1161000000,trial=1167000000,blind=1173000000),sources=[0],max_waves=4,seconds=999,blind_panels=1,deposit=154,epoch=2)
    r=E/(a.out or ('wire1' if a.wire else 'run1'));r.mkdir();now=time.monotonic();files=[Path(__file__),E/'MODEL.md',E/'contract.json',E/'arena387.py',E/'learner387.py',D6/'crossover386.py',D5/'inquiry385_fixed.py',D5/'arena385_fixed.py',D4/'learn384.py',D3/'arena383.py',old/'train_end.json']
    for i in cfg['sources']:files += [D6/'run1'/str(i)/'frozen386.json',old/str(i)/'adopt.json',D4/'run1'/str(i)/'frozen.json',D3/'run1'/str(i)/'frozen383.npz']
    save(r/'start.json',dict(cfg=cfg,pins=B.pin(files),utc=utc()));ctx=mp.get_context('spawn');cons=[];ps=[];waves=0;secs=0.;ok=False;phys={};checkpoints={}
    def receive(tag):
        rr=[]
        for c in cons:
            t,v=c.recv()
            if t!=tag:raise RuntimeError(str(v))
            rr.append(v)
        return rr
    def send(t,j):
        for c in cons:c.send((t,j))
    try:
        for i in cfg['sources']:
            p,c=ctx.Pipe();proc=ctx.Process(target=worker,args=(i,cfg,r,old,c));proc.start();c.close();cons.append(p);ps.append(proc)
        assert receive('ready')==cfg['sources'];ts=time.monotonic();co=Counter()
        with (r/'waves.jsonl').open('x',encoding='utf8',buffering=1) as log:
            while waves<cfg['max_waves']:
                send('practice',waves)
                for v in receive('wave'):co.update(v)
                waves+=1;secs=time.monotonic()-ts;log.write(json.dumps(dict(waves=waves,seconds=secs,physical=co))+'\n')
                for point in (600,1200):
                    if secs>=point and point not in checkpoints:
                        send('snapshot',point);assert receive('snap')==cfg['sources'];checkpoints[point]=dict(waves=waves,seconds=secs)
                if secs>=cfg['seconds']:break
        phys['practice']=co;save(r/'train_end.json',dict(waves=waves,seconds=secs,physical=co,checkpoints=checkpoints,utc=utc()));send('assess',0);res=receive('done')
        for p in ps:p.join()
        phys.update(trial=sum((v[0] for v in res),Counter()),blind=sum((v[1] for v in res),Counter()));ok=all(p.exitcode==0 for p in ps)
    finally:
        if not ok:
            for p in ps:
                if p.is_alive():p.terminate()
            for p in ps:p.join()
        for c in cons:c.close()
        save(r/'exit.json',dict(complete=ok,waves=waves,train_seconds=secs,elapsed=time.monotonic()-now,physical=phys,utc=utc()))
    assert ok
if __name__=='__main__':main()
