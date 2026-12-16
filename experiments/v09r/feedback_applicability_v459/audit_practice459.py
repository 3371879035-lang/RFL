"""Existing training practices only: verify source-state matching; describe why a single real effect is evidence rather than law."""
from source459 import *
def states(arg):
    folder,r=arg
    if not r['rows']:return np.zeros(4,'i8')
    with np.load(folder/r['file']) as f:rows=list(zip(f['roots'][:,0],f['switch']))
    ids={int(rt) for rt,k in rows};m0={}
    with gzip.open(folder/f"raw_{r['i']}.jsonl.gz",'rb') as f:
        for l in f:
            if not l.startswith(b'["enacted",'):continue
            pp=l.split(b',',5);root=int(pp[1][1:]);t=int(pp[3])
            if root not in ids or t not in (111,112):continue
            row=json.loads(l)[1];m0[tuple(row[:4])]=tuple(row[-1]['tr'][0][0])
    ct=np.zeros(4,'i8')
    for root,k in rows:
        for t in (111,112):
            for a,b in w.Q:
                aa=m0[int(root),int(k),t,a];bb=m0[int(root),int(k),t,b]
                ct[int(aa!=bb)]+=1
        for a in range(4):ct[2+int(m0[int(root),int(k),111,a]!=m0[int(root),int(k),112,a])]+=1
    return ct
def run(out):
    tasks=[(d,r) for d in sorted(ARCH.glob('train_[0-9][0-9][0-9]')) for r in p.rd(d/'manifest.json')['shards']]
    with ThreadPoolExecutor(4) as e:counts=np.sum(list(e.map(states,tasks)),axis=0)
    with np.load(out/'train_cache.npz') as f:
        tr=f['traces'];sy=f['z'];dif=tr[:,:,m.R]-tr[:,:,m.L];same=np.isclose(dif[:,0],dif[:,1],atol=1e-7).all(-1)
        r=dict(train_only=True,same_trial_start_equality=dict(equal=int(counts[0]),unequal=int(counts[1])),
            across_trial_initial_equality_by_program=dict(equal=int(counts[2]),unequal=int(counts[3])),
            repeat_same_public_difference_vector=int(same.sum()),two_trial_questions=int(same.size),repeat_same_legacy_receipt=int((sy[:,0]==sy[:,1]).sum()))
    p.wr(out/'practice_audit.json',r);print(p.enc(r))
if __name__=='__main__':run(Path(sys.argv[1]).resolve())
