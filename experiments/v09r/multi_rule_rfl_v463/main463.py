from trial463 import *
from validate463 import wiring,validate
import audit463
FILES=['arena463.py','fit463.py','brain463.py','trial463.py','validate463.py','audit463.py','main463.py','PROTOCOL.md','METHOD.md','manifest.json','library.json','model.json','training_design.json']
def lock():
    put('manifest.json',dict(roots={s:roots(s) for s in SPLITS},train_rate=.225,stream_rates=[.225,.40],stream_length=7,
        fee=FEE,edge=1/16,primary_pp=10,minimum_direction_stratum=4,future_tapes=[8000,8031]))
    dep={}
    for m in list(sys.modules.values()):
        f=getattr(m,'__file__',None)
        if f:
            p=Path(f).resolve()
            if p.suffix=='.py' and p.is_relative_to(HERE.parents[2]) and not p.is_relative_to(HERE):
                dep[p.relative_to(HERE.parents[2]).as_posix()]=hashlib.sha256(p.read_bytes()).hexdigest()
    put('lock.json',dict(files={f:sha(f) for f in FILES},dependencies=dep))
def verify():
    l=rd('lock.json')
    assert all(sha(f)==h for f,h in l['files'].items())
    assert all(hashlib.sha256((HERE.parents[2]/f).read_bytes()).hexdigest()==h for f,h in l['dependencies'].items())
def main():
    mode=sys.argv[1];model=rd('model.json');B=Brain({k:v for k,v in model.items() if k!='ids'})
    if mode=='lock':lock();return
    verify()
    if mode=='validation':
        wiring(B);seal('wire',causal(B,'wire'));grade('wire',B);put('wire_audit.json',audit463.mech('wire'));validate(B)
    if mode=='commit':
        assert (HERE/'calibration.json').exists() and (HERE/'wire_audit.json').exists()
        seal('causal',causal(B,'causal'));seal('stream',streams(B))
    if mode=='grade':
        for s in ('causal','stream'):grade(s,B)
        audit=audit463.compute();fn=sorted(p.name for p in HERE.glob('*.json') if p.name!='RESULTS.json')
        put('RESULTS.json',dict(stage='stopped_after_both_pilots',files={f:rd(f) for f in fn},hashes={f:sha(f) for f in fn},audit=audit))
if __name__=='__main__':main()

