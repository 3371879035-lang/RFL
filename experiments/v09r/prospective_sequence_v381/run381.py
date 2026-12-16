from arena381 import *
import argparse,multiprocessing as mp,time,traceback
def child(i,cfg,r,p):
    try:
        B.setup_cpu();s=Study(i,cfg,r);p.send(('ready',i))
        while True:
            ph,w=p.recv()
            if ph in ('explore','practice'):p.send(('wave',dict(s.block(ph,w)[0])))
            elif ph=='seal_late':s.snap('late');p.send(('sealed',i))
            else:
                assert ph=='assess';s.snap('early');co,raw=s.block('trial',0);s.ok381={(k,ar):raw[k][ar]>0 for k in K for ar in ROLES};save(s.d/'adopt.json',{k+'_'+ar:v for (k,ar),v in s.ok381.items()})
                bb=Counter()
                for j in range(cfg['blind_panels']):bb.update(s.block('blind',j)[0])
                p.send(('done',dict(trial=co,blind=bb)));break
    except BaseException:
        err=traceback.format_exc();(r/f'failure_{i}.txt').write_text(err,encoding='utf8');p.send(('error',err));raise
    finally:p.close()
def execute(cfg,r):
    r.mkdir();hist=P0/'run2';hc=read(hist/'start.json')['cfg'];files=[E/'contract.json',E/'MODEL.md',E/'arena381.py',E/'learn381.py',Path(__file__),P0/'run380_wirefix.py',P8/'run378.py',hist/'start.json']
    for i in cfg['sources']:
        files += [P8/'run1'/str(i)/f for f in ('adopt.json','frozen.npz')]
        files += [hist/str(i)/f'{w:02}_practice'/f for w in range(hc['waves']) for f in ('before.npz','parent_issued.npz','inquiries_before_alternative.npz','issued_packs.npz','observed.npz','factual.npz')]
    save(r/'start.json',dict(utc=utc(),cfg=cfg,pins=B.pin(files)));ctx=mp.get_context('spawn');pp=[];con=[];ok=False;dur={};ct={};ww={};ts=time.monotonic()
    def send(k,w):
        for p in con:p.send((k,w))
    def get(tag):
        arr=[]
        for p in con:
            k,v=p.recv()
            if k!=tag:raise RuntimeError(str(v))
            arr.append(v)
        return arr
    try:
        for i in cfg['sources']:
            p,q=ctx.Pipe();pr=ctx.Process(target=child,args=(i,cfg,r,q));pr.start();q.close();con.append(p);pp.append(pr)
        assert get('ready')==cfg['sources']
        with (r/'waves.jsonl').open('x',encoding='utf8',buffering=1) as f:
            for ph in ('explore','practice'):
                s=time.monotonic();cc=Counter();w=0
                while w<cfg['max_waves']:
                    send(ph,w)
                    for c in get('wave'):cc.update(c)
                    w+=1;dt=time.monotonic()-s;f.write(json.dumps(dict(phase=ph,waves=w,elapsed=dt,physical=cc))+'\n')
                    if dt>=cfg['seconds'][ph]:break
                ww[ph]=w;dur[ph]=dt;ct[ph]=cc
                if ph=='explore':send('seal_late',w);assert get('sealed')==cfg['sources']
        save(r/'train_end.json',dict(utc=utc(),waves=ww,seconds=dur,physical=ct));send('assess',0);result=get('done')
        for p in pp:p.join()
        ok=all(p.exitcode==0 for p in pp)
        for ph in ('trial','blind'):ct[ph]=sum((Counter(z[ph]) for z in result),Counter())
    finally:
        if not ok:
            for p in pp:
                if p.is_alive():p.terminate()
            for p in pp:p.join()
        for p in con:p.close()
        save(r/'exit.json',dict(utc=utc(),complete=ok,elapsed=time.monotonic()-ts,waves=ww,training_seconds=dur,physical=ct))
    assert ok
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');a=ap.parse_args();cfg=C.copy()
    if a.wire:cfg.update(seed=38187457,lottery=38171093,sources=[0],phases=dict(explore=180,practice=180,trial=240,blind=240),starts=dict(explore=750000000,practice=756000000,trial=762000000,blind=768000000),tickets=12,seconds=dict(explore=999,practice=999),max_waves=2,blind_panels=1,hist_steps=30,steps_nn=8)
    execute(cfg,E/('wire1' if a.wire else 'run1'))
