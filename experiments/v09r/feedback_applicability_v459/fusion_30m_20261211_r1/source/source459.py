from pathlib import Path
import sys,os,gzip,json,time,hashlib
from functools import lru_cache
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
HERE=Path(__file__).resolve().parent
V458=HERE.parent/'learning_to_inquire_v458'
sys.path.insert(0,str(V458))
import arena458 as old
from credit458 import torch,np,nn,p,m,w,W,BUD,PUB
D=30; ROOT=850*10**12; PART='blend459_field'
ARCH=old.RUN; ALLOC=V458/'run_45m_20261211'/'ck'/'final.pt'
SEEDS=(45911,45923,45941); MODES=('fusion','facts','shuffle')
def compact(x):
    tr=x['tr']; sub=x['sub'];n=len(tr);assert n==len(sub) and n>0
    state=np.tanh(np.array([r[0][1:9] for r in tr],np.float32)/4.)
    act=np.array([r[2] for r in tr])!=np.array(sub)
    return np.asarray([v for h in (3,7,14) for v in (min(n,h)/h,*state[min(n,h)-1],act[:h].mean())],dtype='f4')
def readshard(arg):
    folder,rec=arg
    raw=folder/f"raw_{rec['i']}.jsonl.gz";d=folder/rec['file']
    assert p.dig(d)==rec['data'] and p.dig(raw)==rec['raw']
    if not rec['rows']:return None
    with np.load(d) as f:z={k:f[k] for k in (*PUB,'roots','switch','z','qfee','vd','vfee','bv','bc','yb','by')}
    # Keep only physical train-context and practice traces. No hidden family enters features.
    who=set(map(int,z['roots'][:,0]));book={}
    with gzip.open(raw,'rb') as f:
        for line in f:
            if not line.startswith(b'["enacted",'):continue
            # The log prefix contains root, regime, time, action before the potentially long payload.
            prefix=line.split(b',',5)
            root=int(prefix[1][1:]);t=int(prefix[3]);act=int(prefix[4])
            if root not in who or (t not in (111,112) and not(t==101 and act<2) and not(t==109 and act==0)):continue
            _,row=json.loads(line);book[tuple(row[:4])]=compact(row[4])
    hst=[];now=[];samp=[]
    for r,k in zip(z['roots'][:,0],z['switch']):
        r=int(r);k=int(k)
        hst.append([book[r,0,101,a] for a in (0,1)]);now.append(book[r,k,109,0])
        samp.append([[book[r,k,t,a] for a in range(4)] for t in (111,112)])
    z['history']=np.stack(hst);z['current']=np.stack(now);z['traces']=np.stack(samp)
    return z
def extract(out):
    tasks=[(d,rec) for d in sorted(ARCH.glob('train_[0-9][0-9][0-9]')) for rec in p.rd(d/'manifest.json')['shards']]
    with ThreadPoolExecutor(6) as pool:rows=[x for x in pool.map(readshard,tasks) if x is not None]
    z={k:np.concatenate([r[k] for r in rows]) for k in rows[0]};assert len(z['roots'])==12338 and len(np.unique(z['roots']))==2*len(z['roots'])
    with (out/'train_cache.npz').open('xb') as f:np.savez_compressed(f,**z)
    p.wr(out/'archive.json',dict(streams=len(z['roots']),shards=len(tasks),original='V457 train ONLY',components=D,cache=p.dig(out/'train_cache.npz')))
    return z
def context_features(pub):
    with torch.inference_mode():
        h,it,pa,b,lg=old.encoded(pub)
        return tuple(x.detach().cpu().numpy().copy() for x in (h,it,pa,b,m.expval(lg)))
def compiled(z):
    b=[]
    for j in range(0,len(z['roots']),256):b.append(context_features({k:z[k][j:j+256] for k in PUB}))
    return tuple(np.concatenate([x[k] for x in b]) for k in range(5))
def simple(out):return p.rd(out/'status.json') if (out/'status.json').exists() else {}
def stamp(out,phase,**kw):
    from datetime import datetime
    msg=dict(phase=phase,local=datetime.now().astimezone().isoformat(timespec='seconds'),**kw)
    tmp=out/'progress.tmp';tmp.write_text(json.dumps(msg,ensure_ascii=False),encoding='utf8');tmp.replace(out/'status.json')
