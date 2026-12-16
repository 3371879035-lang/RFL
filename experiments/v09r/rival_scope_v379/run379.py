from arena379 import *
import argparse,multiprocessing as mp,time,traceback
def worker(i,cfg,root,pipe):
    try:
        B.setup_cpu();s=Study(i,cfg,root);pipe.send(('ready',i))
        while True:
            tag,n=pipe.recv()
            if tag=='train':pipe.send(('wave',s.wave(n)))
            else:
                assert tag=='assess';pipe.send(('done',s.assess()));break
    except BaseException:
        tr=traceback.format_exc();(root/f'failure_{i}.txt').write_text(tr,encoding='utf8');pipe.send(('error',tr));raise
    finally:pipe.close()
def execute(cfg,root):
    root.mkdir();pins=B.pin([E/'MODEL.md',E/'contract.json',E/'arena379.py',E/'learner379.py',Path(__file__),P8/'run378.py',P8/'run1/exit.json',*[P8/'run1'/str(i)/p for i in cfg['sources'] for p in ('frozen.npz','adopt.json')]])
    save(root/'start.json',dict(utc=utc(),cfg=cfg,pins=pins));ctx=mp.get_context('spawn');con=[];procs=[];train=Counter();trial=Counter();blind=Counter();w=0;ok=False
    def gather(tag):
        out=[]
        for p in con:
            k,v=p.recv()
            if k!=tag:raise RuntimeError(str(v))
            out.append(v)
        return out
    try:
        for i in cfg['sources']:
            p,q=ctx.Pipe();pr=ctx.Process(target=worker,args=(i,cfg,root,q));pr.start();q.close();con.append(p);procs.append(pr)
        assert gather('ready')==cfg['sources'];t=time.monotonic();save(root/'train_start.json',dict(utc=utc()))
        with (root/'waves.jsonl').open('x',encoding='utf8',buffering=1) as f:
            while w<cfg['max_waves']:
                for p in con:p.send(('train',w))
                for v in gather('wave'):train.update(v)
                w+=1;elapsed=time.monotonic()-t;f.write(json.dumps(dict(waves=w,elapsed=elapsed,physical=train))+'\n')
                if elapsed>=cfg['seconds']:break
        save(root/'train_end.json',dict(utc=utc(),waves=w,elapsed=elapsed,stop='clock' if elapsed>=cfg['seconds'] else 'cap'))
        for p in con:p.send(('assess',w))
        for v in gather('done'):trial.update(v['trial']);blind.update(v['blind'])
        for p in procs:p.join()
        ok=all(p.exitcode==0 for p in procs)
    finally:
        if not ok:
            for p in procs:
                if p.is_alive():p.terminate()
            for p in procs:p.join()
        for p in con:p.close()
        save(root/'exit.json',dict(complete=ok,waves=w,utc=utc(),training=train,trial=trial,blind=blind))
    assert ok
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');args=ap.parse_args();cfg=C.copy();r=E/('wire1' if args.wire else 'run1')
    if args.wire:cfg.update(seed=37912987,lottery=37922961,sources=[0],phases=dict(life=240,test=240,trial=240,blind=240),starts=dict(life=588000000,test=594000000,trial=600000000,blind=606000000),tickets=9,seconds=1000,max_waves=3,blind_panels=1)
    execute(cfg,r)
