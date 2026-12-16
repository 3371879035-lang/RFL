from arena390 import *
import time,traceback,argparse,multiprocessing as mp
def worker(i,cfg,r,pipe):
    try:
        B.setup_cpu();torch.set_num_threads(1);s=Study(i,cfg,r);s.boot();s.freeze('initial');pipe.send(('ready',i))
        while True:
            mode,j=pipe.recv()
            if mode=='stamp':s.freeze('at_'+str(j));pipe.send(('saved',i));continue
            if mode=='practice':
                result=s.block(mode,j);pipe.send(('wave',result));continue
            assert mode=='assess'
            for h in s.md.values():h.commit()
            s.freeze('frozen');tr=s.block('trial',0)
            for k,sc in tr['scores'].items():s.use[k]=sc['checked_active']>max(0,sc['inc389'])
            save(s.d/'adopt.json',s.use);bl=[s.block('blind',j) for j in range(cfg['blind_panels'])]
            pipe.send(('done',(tr,bl)));break
    except BaseException:
        err=traceback.format_exc();(r/f'failure_{i}.txt').write_text(err,encoding='utf8');pipe.send(('error',err));raise
    finally:pipe.close()
def main():
    pa=argparse.ArgumentParser();pa.add_argument('--wire',action='store_true');args=pa.parse_args();cfg=dict(C)
    if args.wire:cfg.update(seed=39099163,lottery=39077773,phases=dict(practice=180,trial=240,blind=240),starts=dict(practice=1381000000,trial=1387000000,blind=1393000000),sources=[0],seconds=999,max_waves=4,blind_panels=1,preview_sites=8,n_check=8,n_evaluate=10,refresh=2,credit=420,warm_epochs=2)
    r=E/('wire1' if args.wire else 'run1');r.mkdir();srcs=cfg['sources']
    files=[E/n for n in ('MODEL.md','contract.json','model390.py','tickets390.py','inquiry390.py','arena390.py','history390.py','run390.py','run390plus.py','MEASURE.md','memory/summary.json')]+[P9/'arena389.py',P9/'run1'/'train_end.json',P8/'arena388i2.py']
    for i in srcs:files.extend([E/'memory'/f'{i}.npz',P9/'run1'/str(i)/'frozen.json',P9/'run1'/str(i)/'adopt.json',P8/'run1'/str(i)/'frozen388.json',D4/'run1'/str(i)/'frozen.json'])
    save(r/'start.json',dict(utc=utc(),cfg=cfg,pins=B.pin(files)));ctx=mp.get_context('spawn');pipes=[];ps=[];marks={};elapsed=0.;waves=0;ok=False;start=time.monotonic();tot={name:Counter() for name in cfg['phases']}
    def send(t,j):
        for p in pipes:p.send((t,j))
    def get(t):
        out=[]
        for p in pipes:
            k,v=p.recv()
            if k!=t:raise RuntimeError(v)
            out.append(v)
        return out
    try:
        for i in srcs:
            p,c=ctx.Pipe();w=ctx.Process(target=worker,args=(i,cfg,r,c));w.start();c.close();pipes.append(p);ps.append(w)
        assert get('ready')==srcs;ts=time.monotonic()
        with (r/'waves.jsonl').open('x',encoding='utf8',buffering=1) as log:
            while waves<cfg['max_waves']:
                send('practice',waves)
                for v in get('wave'):tot['practice'].update(v['cost']);tot['practice']['screened']+=v['screened']
                waves+=1;elapsed=time.monotonic()-ts;log.write(json.dumps(dict(waves=waves,seconds=elapsed,items=dict(tot['practice'])))+'\n')
                for atime in (700,1400):
                    if elapsed>=atime and atime not in marks:
                        send('stamp',atime);assert get('saved')==srcs;marks[atime]=dict(waves=waves,seconds=elapsed)
                if elapsed>=cfg['seconds']:break
        save(r/'train_end.json',dict(utc=utc(),waves=waves,seconds=elapsed,marks=marks));send('assess',0)
        for tr,b in get('done'):
            for n,li in [('trial',[tr]),('blind',b)]:
                for z in li:tot[n].update(z['cost']);tot[n]['screened']+=z['screened']
        for w in ps:w.join()
        ok=all(w.exitcode==0 for w in ps)
    finally:
        if not ok:
            for w in ps:
                if w.is_alive():w.terminate()
            for w in ps:w.join()
        for p in pipes:p.close()
        save(r/'exit.json',dict(complete=ok,waves=waves,train_seconds=elapsed,total_seconds=time.monotonic()-start,utc=utc(),totals=tot))
    assert ok
if __name__=='__main__':main()
