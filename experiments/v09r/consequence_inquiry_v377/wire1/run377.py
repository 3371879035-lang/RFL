from arena377 import *
import argparse,multiprocessing as mp,traceback,time
def child(i,cfg,root,p):
    try:
        B.setup_cpu();s=Study(i,cfg,root);p.send(('ready',i))
        while True:
            tag,w=p.recv()
            if tag=='train':p.send(('wave',s.wave(w)))
            else:
                assert tag=='freeze';s.freeze();co=Counter()
                for j in range(cfg['blind_panels']):v0,_=s.block('blind',j);co.update(v0)
                p.send(('complete',co));break
    except BaseException:
        report=traceback.format_exc();(root/f'error_{i}.txt').write_text(report,encoding='utf8');p.send(('error',report));raise
    finally:p.close()
def execute(cfg,root):
    root.mkdir();pins=B.pin([E/'MODEL.md',E/'contract.json',Path(__file__),E/'arena377.py',E/'model377.py',P6/'run376.py',P6/'run1/exit.json',*[P6/'run1'/str(i)/'frozen.npz' for i in cfg['sources']]])
    save(root/'start.json',dict(utc=utc(),config=cfg,pins=pins))
    ctx=mp.get_context('spawn');workers=[];conns=[];training=Counter();blind=Counter();w=0;ok=False
    def gather(tag):
        ret=[]
        for p in conns:
            actual,v0=p.recv()
            if actual!=tag:raise RuntimeError(str(v0))
            ret.append(v0)
        return ret
    try:
        for i in cfg['sources']:
            p,q=ctx.Pipe();pr=ctx.Process(target=child,args=(i,cfg,root,q));pr.start();q.close();conns.append(p);workers.append(pr)
        assert gather('ready')==cfg['sources'];t0=time.monotonic();save(root/'training_start.json',dict(utc=utc()))
        with (root/'waves.jsonl').open('x',encoding='utf8',buffering=1) as log:
            while w<cfg['max_waves']:
                for p in conns:p.send(('train',w))
                for co in gather('wave'):training.update(co)
                w+=1;elapsed=time.monotonic()-t0;log.write(json.dumps(dict(waves=w,elapsed=elapsed,physical=training))+'\n')
                if elapsed>=cfg['seconds']:break
        save(root/'training_end.json',dict(utc=utc(),elapsed=elapsed,waves=w,reason='time' if elapsed>=cfg['seconds'] else 'wave_cap'))
        for p in conns:p.send(('freeze',w))
        for co in gather('complete'):blind.update(co)
        for pr in workers:pr.join()
        ok=all(pr.exitcode==0 for pr in workers)
    finally:
        if not ok:
            for pr in workers:
                if pr.is_alive():pr.terminate()
            for pr in workers:pr.join()
        for p in conns:p.close()
        save(root/'exit.json',dict(complete=ok,utc=utc(),waves=w,training=training,blind=blind))
    assert ok
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');args=ap.parse_args()
    cfg=C.copy();base='run1'
    if args.wire:
        cfg.update(seed=37952201,lottery=37944211,sources=[0],phases=dict(practice=180,trial=180,blind=180),starts=dict(practice=482000000,trial=488000000,blind=494000000),tickets=8,warm_steps=3,steps=2,seconds=999,max_waves=2,blind_panels=1);base='wire1'
    execute(cfg,E/base)
