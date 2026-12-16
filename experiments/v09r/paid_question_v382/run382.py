from arena382 import *
import argparse,multiprocessing as mp,time,traceback
def worker(i,cfg,r,p):
    try:
        B.setup_cpu();s=Study(i,cfg,r);p.send(('ready',i))
        while True:
            tag,w=p.recv()
            if tag=='train':p.send(('wave',dict(s.block('practice',w)[0])))
            else:
                assert tag=='assess';s.freeze('frozen');co,tab=s.block('trial',0);s.ap={(k,a):tab[k][a]>0 for k in K for a in ROLES}
                save(s.d/'adopt.json',{k+'_'+a:b for (k,a),b in s.ap.items()});held=Counter()
                for j in range(cfg['blind_panels']):held.update(s.block('blind',j)[0])
                p.send(('done',dict(trial=co,blind=held)));break
    except BaseException:
        err=traceback.format_exc();(r/f'failure_{i}.txt').write_text(err,encoding='utf8');p.send(('error',err));raise
    finally:p.close()
def run(cfg,r):
    r.mkdir();files=[Path(__file__),E/'arena382.py',E/'question382.py',E/'MODEL.md',E/'contract.json',P1/'arena381.py',P1/'policy381.py',P1/'learn381.py',P1/'run1'/'train_end.json']
    for i in cfg['sources']:
        w=P1/'run1'/str(i);files += [w/p for p in ('early_frozen.npz','late_frozen.npz','memory_frozen.npz','adopt.json')]
        files += [w/f'{j:03}_practice'/f for j in range(read(P1/'run1/train_end.json')['waves']['practice']) for f in ('before.npz','early_commit.npz','observed.npz')]
    save(r/'start.json',dict(utc=utc(),cfg=cfg,pins=B.pin(files)));ctx=mp.get_context('spawn');ps=[];con=[];ok=False;ct={};w=0;dt=0.;now=time.monotonic()
    def send(t,w):
        for ch in con:ch.send((t,w))
    def get(tag):
        out=[]
        for ch in con:
            t,d=ch.recv()
            if t!=tag:raise RuntimeError(str(d))
            out.append(d)
        return out
    try:
        for i in cfg['sources']:
            p,q=ctx.Pipe();pr=ctx.Process(target=worker,args=(i,cfg,r,q));pr.start();q.close();con.append(p);ps.append(pr)
        assert get('ready')==cfg['sources'];s0=time.monotonic();co=Counter()
        with (r/'waves.jsonl').open('x',encoding='utf8',buffering=1) as f:
            while w<cfg['max_waves']:
                send('train',w)
                for v in get('wave'):co.update(v)
                w+=1;dt=time.monotonic()-s0;f.write(json.dumps(dict(waves=w,seconds=dt,physical=co))+'\n')
                if dt>=cfg['seconds']:break
        ct['practice']=co;save(r/'train_end.json',dict(utc=utc(),waves=w,seconds=dt,physical=co));send('assess',w);out=get('done')
        for pr in ps:pr.join()
        ok=all(p.exitcode==0 for p in ps)
        for ph in ('trial','blind'):ct[ph]=sum((Counter(v[ph]) for v in out),Counter())
    finally:
        if not ok:
            for pr in ps:
                if pr.is_alive():pr.terminate()
            for pr in ps:pr.join()
        for p in con:p.close()
        save(r/'exit.json',dict(complete=ok,utc=utc(),elapsed=time.monotonic()-now,waves=w,train_seconds=dt,physical=ct))
    assert ok
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');a=ap.parse_args();cfg=C.copy()
    if a.wire:cfg.update(seed=38291081,lottery=38257177,sources=[0],phases=dict(practice=360,trial=360,blind=360),starts=dict(practice=800000000,trial=806000000,blind=812000000),seconds=9999,max_waves=4,warm_waves=1,tickets=16,blind_panels=1)
    run(cfg,E/('wire1' if a.wire else 'run1'))
