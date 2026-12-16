"""Complete only the missing V450 blind windows without modifying the original run."""
from run450 import HERE, BASE, Path, ProcessPoolExecutor, np, rd, wr, dig, worker, emit, summarise, load_parts
import argparse, os, traceback

def read_window(f, rec, win, workers):
    assert sorted((e['win'],e['i']) for e in rec)==[(win,i) for i in range(workers)]
    for s in rec:
        p=f/f"raw_{win}_{s['i']}.jsonl.gz"
        assert dig(p)==s['raw']
    return load_parts(f,rec)

def training_roots(run, n):
    roots=set()
    for w in sorted((run/'waves').glob('*/wave.json')):
        m=rd(w)
        for r in m['shards']:
            with np.load(w.parent/r['name'],allow_pickle=False) as d:
                if 'rt' in d: roots.update(map(int,np.unique(d['rt'])))
    assert len(roots)==n
    return roots

def run_blind(src,out):
    cfg=rd(src/'contract.json'); t=rd(src/'training.json')
    assert t['seconds']==cfg['hours']*3600 and not cfg['smoke']
    for files,base in ((cfg['code'],HERE),(cfg['start_model'],BASE)):
        assert all(dig(base/k)==v for k,v in files.items())
    paths=[(tag,str(Path(p).resolve())) for tag,p,_,_ in t['snapshots']]
    hashes={}
    for tag,p0 in paths:
        p=Path(p0);assert p.parent==src/'checkpoints'
        expected=t['model_hash'] if tag=='h14' else rd(src/'waves'/p.stem[1:]/'wave.json')['model_hash']
        hashes[tag]=dig(p);assert hashes[tag]==expected
    assert paths[-1][0]=='h14'
    first=src/'blind'; workers=cfg['workers']; completed=rd(first/'window_0.json')
    assert not list(first.glob('window_[1-9].json'))
    assert sorted((e['i'] for e in completed))==list(range(workers))
    old=read_window(first,completed,0,workers)
    planned=list(range(1,cfg['field_windows']))
    bind=dict(original=str(src),training=dig(src/'training.json'),original_broken_status=dig(src/'status.json'),
              original_contract=dig(src/'contract.json'),recovery_code=dig(Path(__file__)),
              states=hashes,reused_window0=dig(first/'window_0.json'),reused_cases=int(len(old['rt'])),
              original_field_indices=planned,modification='Fresh output/world directory per missing window, original worker unchanged.',
              new_training_updates=0)
    wr(out/'binding.json',bind)
    status=dict(phase='evaluation',pid=os.getpid()); stages=[old]; manifests=completed.copy()
    emit(out,status,'blind_resume',reused_windows=[0],remaining_indices=planned,blind_cases=len(old['rt']))
    try:
        with ProcessPoolExecutor(workers) as pool:
            for win in planned:
                d=out/f'window_{win:02d}';(d/'world').mkdir(parents=True)
                rec=list(pool.map(worker,[('blind',str(d),i,win,cfg['field_arrivals'],paths,float('inf')) for i in range(workers)]))
                wr(d/'window.json',rec)
                data=read_window(d,rec,win,workers);stages.append(data);manifests.extend(rec)
                emit(out,status,'blind_window_completed',completed_blind_windows=len(stages),
                     blind_cases=sum(len(x['rt']) for x in stages),last_window=win)
        all_data={k:np.concatenate([a[k] for a in stages]) for k in old}
        all_pairs=set(zip(map(int,all_data['rt']),map(int,all_data['b'])))
        assert len(all_pairs)==len(all_data['rt'])
        arms=completed[0]['arms'];assert all(e['arms']==arms for e in manifests if e['arms'])
        assert all_data['Y'].shape==(len(all_pairs),len(arms),cfg['blind_future'])
        assert dig(src/'training.json')==bind['training'] and dig(src/'status.json')==bind['original_broken_status']
        assert all(dig(Path(p))==hashes[k] for k,p in paths)
        roots=training_roots(src,t['roots'])
        rs=summarise(out,all_data,arms,'h14',roots)
        emit(out,status,'finished',phase='done',result=str(out/'result.json'),cases=rs['cases'],
             evaluation_roots=rs['roots'],primary=rs['contrasts'][0],gradient_updates=0)
    except BaseException:
        emit(out,status,'failed',phase='failed',error=traceback.format_exc())
        raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('original',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    s=a.original.resolve();o=a.output.resolve();o.mkdir()
    run_blind(s,o)
