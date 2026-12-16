"""Publish stored-only V450 results after every one of the six blind windows is captured."""
from finish450 import read_window, training_roots
from run450 import HERE, Path, np, rd, wr, dig, summarise, BUD, clumps, utc
import argparse

def main(src,capture,out):
    binding=rd(capture/'binding.json');cfg=rd(src/'contract.json');t=rd(src/'training.json')
    assert binding['training']==dig(src/'training.json') and binding['original_broken_status']==dig(src/'status.json')
    assert t['model_hash']==dig(Path(t['snapshots'][-1][1]))
    dirs=[src/'blind']+[capture/f'window_{i:02d}' for i in range(1,cfg['field_windows'])]
    paths=[dirs[0]/'window_0.json']+[d/'window.json' for d in dirs[1:]]
    rs=[rd(p) for p in paths];data=[read_window(d,r,i,cfg['workers']) for i,(d,r) in enumerate(zip(dirs,rs))]
    a={k:np.concatenate([i[k] for i in data]) for k in data[0]};N=len(a['rt'])
    # Source tracks and panels can intentionally use the same root tape.
    # Count occurrences by the execution key, and correlations by the root.
    occurrence=list(zip(a['rt'],a['b'],a['k'],a['group']))
    assert len(set(occurrence))==N
    arms=rs[0][0]['arms'];assert all(e['arms']==arms for r in rs for e in r if e['arms'])
    assert a['Y'].shape==(N,len(arms),cfg['blind_future'])
    roots=training_roots(src,t['roots'])
    result=summarise(out,a,arms,'h14',roots)
    y=a['Y'].mean(-1);v=a['result'];z=1000*y*(1-v[:,:,2]/BUD)
    win=a['group']//cfg['workers'];root_panels={};root_windows={}
    for rt,g,w in zip(a['rt'],a['group'],win):
        root_panels.setdefault(int(rt),set()).add(int(g))
        root_windows.setdefault(int(rt),set()).add(int(w))
    def mean0(take,val):
        g=clumps(a['rt'][take]);return float(np.average(val[take],weights=1/np.bincount(g)[g]))
    inspect={}
    for a0,b0 in [('self_h14','ordinary_h14'),('self_h14','same_count'),('self_h14','v449'),('self_h14','no_extra'),('self_h14','self_h03_5'),('self_h14','self_h10_5')]:
        dv=z[:,arms.index(a0)]-z[:,arms.index(b0)]
        inspect[a0+'-'+b0]=dict(each_window=[mean0(win==i,dv) for i in range(len(rs))],
                               excluding_one_window=[mean0(win!=i,dv) for i in range(len(rs))])
    wr(out/'source_audit.json',dict(utc=utc(),contract=dig(src/'contract.json'),training_sha=binding['training'],
                                    completion_failure=dig(capture/'status.json'),window_files={str(p):dig(p) for p in paths},
                                    unique_execution_cases=N,roots=result['roots'],
                                    roots_cross_panels=sum(len(g)>1 for g in root_panels.values()),roots_cross_windows=sum(len(g)>1 for g in root_windows.values()),
                                    result=dig(out/'result.json'),roots_cross_train=0,training_roots_checked=len(roots),
                                    no_new_environments=True,no_new_fit=True,window_sensitivity=inspect))
    print(f'Completed {len(rs)} original windows, {N} cases, {result["roots"]} tapes. No new simulation or fit.',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('original',type=Path);p.add_argument('capture',type=Path);a=p.parse_args()
    out=a.capture/'report';out.mkdir();main(a.original,a.capture,out)
