from arena375 import *
import multiprocessing as mp,time,traceback
R=E/'run1'
def child(i,p):
    try:
        B.setup_cpu();s=Study(i,C,R);p.send(('ready',i))
        while True:
            ph,w=p.recv()
            if ph=='train':p.send(('wave',s.wave(w)))
            else:
                assert ph=='blind';s.snapshot(s.d/'frozen.npz');co=Counter()
                for j in range(C['blind_panels']):_,v=s.block('blind',j);co.update(v)
                p.send(('done',co));break
    except BaseException:
        tr=traceback.format_exc();(R/f'failure_{i}.txt').write_text(tr,encoding='utf8');p.send(('error',tr));raise
    finally:p.close()
def main():
    R.mkdir();save(R/'start.json',dict(utc=utc(),pins=B.pin([E/'MODEL.md',E/'contract.json',Path(__file__),E/'arena375.py',Path(M.__file__),P4/'run1/exit.json',*[P4/'run1'/str(i)/'frozen.json' for i in C['sources']]])))
    ctx=mp.get_context('spawn');handles=[];ps=[];train=Counter();blind=Counter();w=0;ok=False
    def gather(key):
        out=[]
        for p in handles:
            tag,v=p.recv()
            if tag!=key:raise RuntimeError(str(v))
            out.append(v)
        return out
    try:
        for i in C['sources']:
            p,q=ctx.Pipe();pr=ctx.Process(target=child,args=(i,q));pr.start();q.close();handles.append(p);ps.append(pr)
        assert gather('ready')==C['sources'];start=time.monotonic();save(R/'training_start.json',dict(utc=utc(),seconds=C['seconds']))
        with (R/'waves.jsonl').open('x',encoding='utf8',buffering=1) as log:
            import json
            while w<C['max_waves']:
                for p in handles:p.send(('train',w))
                for c in gather('wave'):train.update(c)
                w+=1;tm=time.monotonic()-start;log.write(json.dumps(dict(waves=w,elapsed=tm,physical=train))+'\n')
                if tm>=C['seconds']:break
        save(R/'training_end.json',dict(utc=utc(),elapsed=tm,waves=w,stop='clock' if tm>=C['seconds'] else 'wave-cap',physical=train))
        for p in handles:p.send(('blind',w))
        for c in gather('done'):blind.update(c)
        for pr in ps:pr.join()
        ok=all(pr.exitcode==0 for pr in ps)
    finally:
        if not ok:
            for pr in ps:
                if pr.is_alive():pr.terminate()
            for pr in ps:pr.join()
        for p in handles:p.close()
        save(R/'exit.json',dict(complete=ok,utc=utc(),waves=w,training=train,blind=blind))
    assert ok
if __name__=='__main__':main()
