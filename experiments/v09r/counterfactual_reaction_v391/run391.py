from field391 import *
from concurrent.futures import ProcessPoolExecutor
import argparse,time,multiprocessing as mp,traceback
def work(i,c,r,pipe):
    try:
        B.setup_cpu();torch.set_num_threads(1);s=Study391(i,c,r);s.snapshot('initial');pipe.send(('ready',i))
        while True:
            phase,j=pipe.recv()
            if phase=='practice':out=s.block(phase,j);pipe.send(('ok',out));continue
            if phase=='mark':s.snapshot('time_'+str(j));pipe.send(('saved',i));continue
            assert phase=='eval';s.snapshot('frozen');tr=s.block('trial',0);save(s.d/'adopt.json',s.chosen);out=[s.block('blind',v) for v in range(c['blind_panels'])];pipe.send(('done',[tr,*out]));break
    except BaseException:
        err=traceback.format_exc();(r/f'error_{i}.txt').write_text(err,encoding='utf8');pipe.send(('error',err));raise
    finally:pipe.close()
def main():
    a=argparse.ArgumentParser();a.add_argument('--wire',action='store_true');wire=a.parse_args().wire;c=read(P9/'contract.json');c.update(read(E/'contract.json'));r=E/('wire1' if wire else 'run1');r.mkdir()
    if wire:c.update(sources=[0],train_seconds=9999,max_waves=8,cycle=4,validation_waves=1,preview=8,query=6,validation_queries=8,phases=dict(practice=180,trial=240,blind=240),starts=dict(practice=1511000000,trial=1517000000,blind=1523000000),blind_panels=1,leaf_floor=4,max_fit_roots=96,seed=39188901,lottery=39182707)
    files=[E/n for n in ('MODEL.md','contract.json','program391.py','field391.py',Path(__file__).name)]+[P9/n for n in ('sites390r.py','action390r.py','run1/train_end.json','action1/readout/summary.json','transfer1/exit.json')]
    save(r/'start.json',dict(cfg=c,pins=B.pin(files)));ctx=mp.get_context('spawn');pipes=[];children=[];waves=0;elapsed=0.;start=time.monotonic();ok=False;tot=defaultdict(Counter);marks={}
    def get(label):
        res=[]
        for p in pipes:
            l,v=p.recv()
            if l!=label:raise RuntimeError(v)
            res.append(v)
        return res
    def send(l,j):
        for p in pipes:p.send((l,j))
    def collect(y):tot[y['section']].update(y['cost'])
    try:
        for i in c['sources']:
            p,q=ctx.Pipe();w=ctx.Process(target=work,args=(i,c,r,q));w.start();q.close();pipes.append(p);children.append(w)
        assert get('ready')==c['sources'];t=time.monotonic()
        with (r/'practice.jsonl').open('x',encoding='utf8',buffering=1) as log:
            while waves<c['max_waves']:
                send('practice',waves)
                for out in get('ok'):collect(out)
                waves+=1;elapsed=time.monotonic()-t;log.write(json.dumps(dict(waves=waves,seconds=elapsed,phase=out['section'],routes=tot['discover']['native_routes']+tot['check']['native_routes']))+'\n')
                for at in (600,1200):
                    if elapsed>=at and at not in marks:
                        send('mark',at);get('saved');marks[at]=dict(seconds=elapsed,waves=waves)
                if elapsed>=c['train_seconds']:break
        save(r/'train_end.json',dict(waves=waves,seconds=elapsed,marks=marks));send('eval',0)
        for ls in get('done'):
            for out in ls:collect(out)
        for w in children:w.join()
        ok=all(w.exitcode==0 for w in children)
    finally:
        if not ok:
            for w in children:
                if w.is_alive():w.terminate()
            for w in children:w.join()
        for p in pipes:p.close()
        save(r/'exit.json',dict(complete=ok,waves=waves,practice_seconds=elapsed,wall_seconds=time.monotonic()-start,totals=tot))
    assert ok
if __name__=='__main__':main()
