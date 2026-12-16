"""Resume only the five nonexecuted blind windows. Never calls fit; window 0 is read, not run."""
from train451 import work,ProcessPoolExecutor,p,np,Path,stamp,gather,newdir
from model451 import HERE,OLD,ARMS
from report451 import report
import argparse,traceback,gzip,json,hashlib
def jsonout(o,n,v):p.wr(o/n,v)
def origin(folder,rec):
    raw=folder/f"raw_{rec['i']}.jsonl.gz";assert p.dig(raw)==rec['raw'];src=None;out=[]
    with gzip.open(raw,'rb') as f:
        for l in f:
            if l.startswith(b'["source",{'):src=json.loads(l)[1]
            elif l.startswith(b'["public451",'):
                rt,b,F,*_=json.loads(l)[1];out.append((int(rt),src['k'],int(b),int(src['w']),int(src['i']),int(src['h'])))
                assert src['i']==rec['i'] and src['w']==rec['win'] and int(src['root'])==rt
    with np.load(folder/rec['file'],allow_pickle=False) as z:
        assert out==[(int(r),str(k),int(b),w,i,h) for r,k,b,(_,_,_,w,i,h) in zip(z['rt'],z['kind'],z['branch'],out)] if out else 'rt' not in z.files
    assert len(out)==rec['counts'].get('cases',0) and len(out)==len(set(out));return out
def main(run,out):
    out.mkdir();ct=p.rd(run/'contract.json');tr=p.rd(run/'training.json');cp=run/'ck'/'final.pt'
    assert not ct['smoke'] and tr['seconds']>=ct['seconds'] and p.dig(cp)==tr['sha256']
    assert p.dig(OLD)==ct['old_head'] and all(p.dig(HERE/k)==h for k,h in ct['code'].items())
    assert p.rd(run/'status.json')['phase']=='failed' and sorted(d.name for d in run.glob('blind_*'))==['blind_00']
    roots=set()
    for f in sorted(run.glob('train_*/data_*.npz')):
        with np.load(f,allow_pickle=False) as z:roots.update(map(int,z['rt']))
    assert len(roots)==tr['roots']
    first=run/'blind_00';records=p.rd(first/'manifest.json')
    def panel(folder,rec,w):
        assert sorted(z['i'] for z in rec)==list(range(8)) and all(z['win']==w for z in rec)
        ids=[row for sh in rec for row in origin(folder,sh)]
        d=gather(folder,rec);assert len(ids)==len(d['rt'])==len(set(ids))
        return d,ids
    b,ids=panel(first,records,0);stages=[b];allids=set(ids);oldkeys={(r,k,j) for r,k,j,*_ in ids}
    bind=dict(frozen_model=p.dig(cp),original_status=p.dig(run/'status.json'),original_training=p.dig(run/'training.json'),original_contract=p.dig(run/'contract.json'),reused_window0_manifest=p.dig(first/'manifest.json'),reused_cases=len(ids),old_key_collisions=len(ids)-len(oldkeys),execution='unchanged original work on original planned windows 1-5 only; no new training',recovery_code=p.dig(Path(__file__)))
    jsonout(out,'binding.json',bind)
    stamp(out,'blind_resume',reused=len(ids),remaining_windows=[1,2,3,4,5],updates=0)
    try:
        with ProcessPoolExecutor(8) as pool:
            for w in range(1,6):
                d=newdir(out,f'blind_{w:02d}')
                rec=list(pool.map(work,[('blind',i,w,str(d),str(cp),20,float('inf')) for i in range(8)]));jsonout(d,'manifest.json',rec)
                z,id2=panel(d,rec,w);assert not allids.intersection(id2);allids.update(id2);stages.append(z)
                stamp(out,'blind',windows=w+1,cases=len(allids),updates=0)
        data={k:np.concatenate([x[k] for x in stages]) for k in stages[0]}
        assert len(allids)==len(data['rt']) and not set(map(int,data['rt']))&roots and data['future'].shape==(len(allids),len(ARMS),32)
        assert p.dig(cp)==bind['frozen_model'] and p.dig(run/'status.json')==bind['original_status']
        s=report(out,data,tr);stamp(out,'finished',cases=s['cases'],roots=s['roots'],updates=0,primary=s['comparisons']['full-ordinary'])
    except BaseException:
        stamp(out,'failed',detail=traceback.format_exc());raise
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('original',type=Path);ap.add_argument('output',type=Path);a=ap.parse_args();main(a.original.resolve(),a.output.resolve())
