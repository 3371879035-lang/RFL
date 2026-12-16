from arena383 import *
import argparse,time,multiprocessing as mp,traceback
def worker(i,cfg,root,ch):
    try:
        B.setup_cpu();s=Study(i,cfg,root);ch.send(('ready',i))
        while True:
            name,w=ch.recv()
            if name=='practice':ch.send(('wave',s.block(name,w)[0]));continue
            assert name=='assess';s.freeze();co,sc=s.block('trial',0);s.adopt={(k,a):sc[k][a]>0 for k in K for a in ROLES};save(s.d/'adopt.json',{k+'_'+a:b for (k,a),b in s.adopt.items()})
            a=Counter()
            for j in range(cfg['blind_panels']):a.update(s.block('blind',j)[0])
            ch.send(('done',[co,a]));break
    except BaseException:
        msg=traceback.format_exc();(root/f'failure_{i}.txt').write_text(msg,encoding='utf8');ch.send(('error',msg));raise
    finally:ch.close()
def run(cfg,root):
    root.mkdir();files=[Path(__file__),E/'arena383.py',E/'learn383.py',E/'contract.json',E/'MODEL.md',D/'policy382.py',D/'run1'/'completion_after_pause.json']
    for i in cfg['sources']:files += [D/'run1'/str(i)/n for n in ('frozen.npz','adopt.json')]
    save(root/'start.json',dict(cfg=cfg,pins=B.pin(files),utc=utc()));ctx=mp.get_context('spawn');ps=[];con=[];now=time.monotonic();waves=0;dt=0.;ok=False;phys={}
    def receive(tag):
        res=[]
        for c in con:
            v,b=c.recv()
            if v!=tag:raise RuntimeError(str(b))
            res.append(b)
        return res
    def send(a,w):
        for c in con:c.send((a,w))
    try:
        for i in cfg['sources']:
            x,y=ctx.Pipe();p=ctx.Process(target=worker,args=(i,cfg,root,y));p.start();y.close();ps.append(p);con.append(x)
        assert receive('ready')==cfg['sources'];start=time.monotonic();co=Counter()
        with (root/'waves.jsonl').open('x',encoding='utf8',buffering=1) as f:
            while waves<cfg['max_waves']:
                send('practice',waves)
                for rr in receive('wave'):co.update(rr)
                waves+=1;dt=time.monotonic()-start;f.write(json.dumps(dict(waves=waves,seconds=dt,physical=co))+'\n')
                if dt>=cfg['seconds']:break
        phys['practice']=co;save(root/'train_end.json',dict(waves=waves,seconds=dt,physical=co,utc=utc()));send('assess',0);rows=receive('done')
        for p in ps:p.join()
        ok=all(p.exitcode==0 for p in ps);phys.update(trial=sum((r[0] for r in rows),Counter()),blind=sum((r[1] for r in rows),Counter()))
    finally:
        if not ok:
            for p in ps:
                if p.is_alive():p.terminate()
            for p in ps:p.join()
        for c in con:c.close()
        save(root/'exit.json',dict(complete=ok,waves=waves,train_seconds=dt,elapsed=time.monotonic()-now,utc=utc(),physical=phys))
    assert ok
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--wire',action='store_true');a=p.parse_args();cfg=dict(CFG)
    if a.wire:cfg.update(seed=38322317,lottery=38331159,sources=[0],seconds=9999,max_waves=3,tickets=12,phases=dict(practice=240,trial=240,blind=240),starts=dict(practice=850000000,trial=856000000,blind=862000000),blind_panels=1)
    run(cfg,E/('wire1' if a.wire else 'run1'))
