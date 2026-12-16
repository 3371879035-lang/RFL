"""Read only genuine D4/paid memory from V363. Only new copy parameters are refitted; no environment replay."""
from base364 import *
from material364 import rd
from rfl_conditional_bundle_credit_v364 import refits
from analyze361b import independent_book,desc,check_path,effect,near
import json
HIST=R/'histories'
def one(i):
    try:
        setup_cpu();purchases=Counter();b=-1;w=-1;bl=None;peak=0.;cc=Counter()
        with gzip.open(last.EV/f'{i}.jsonl.gz','rt',encoding='utf8') as f:
            for ln in f:
                # Skip try, blind and retained-policy data before deserialization.
                if '"ph":"try"' in ln[:90] or '"ph":"blind"' in ln[:90] or ln.startswith('{"ev":"retain"'):continue
                r=json.loads(ln);ev=r['ev']
                if ev=='open':bl=dict(r,index={rr:j for j,rr in enumerate(r['ids'])})
                elif ev=='arrive':bl['arrival']=r;bl['arrival_index']={rr:j for j,rr in enumerate(r['ids'])}
                elif ev in ('buy_seal','challenge_seal'):
                    if ev=='buy_seal':
                        b=r['bout'];m=state(i,r['anchor']);mem={k:rd(last.EV/f'{i}_{b}_{k}_memory.npz') for k in C['investigate']}
                    else:w=r['wave']
                    js,sel,a,h,q,m0=independent_book(r,bl);pre=m0+h@m.theta;near(r['pre'],pre);d=desc(r,bl,js,q,pre,np.maximum(0,(h*(h@m.P)).sum(1))**.5)
                    if ev=='buy_seal':ix=r['paid']
                    else:ix=sorted({g[k] for g in r['tickets'] for k in C['investigate']})
                    bl.update(seal=r,want={r['ids'][j] for j in ix},sel=sel,paths={},h=h,pre=pre,d=d)
                elif ev=='path' and bl is not None and r['r'] in bl['want']:
                    rid=r['r'];ps=bl['paths'].setdefault(rid,{});k=check_path(r,bl['op'][bl['index'][rid]],bl['arrival']['obs'][bl['arrival_index'][rid]],ps)
                    assert k not in ps and (k is None)==(not ps);ps[k]=r
                elif ev in ('support','experience_update'):
                    row=bl['seal'];truth={}
                    for rid,ps in bl['paths'].items():
                        j=bl['sel'][rid];req=1,row['offer'][j];assert set(ps)=={None,req}
                        g=bl['goal'][bl['index'][rid]];truth[j]=effect(ps[None]['z'],ps[req]['z'],g)
                    assert set(bl['paths'])==bl['want']
                    if ev=='support':
                        ix=row['paid'];u=np.array([truth[j] for j in ix]);assert r['u']==u.tolist() and r['rids']==[row['ids'][j] for j in ix]
                        np.savez_compressed(HIST/f'{i}_{b}_support.npz',phi=bl['h'][ix],x=bl['d'][ix],u=u,e=u-bl['pre'][ix],r=r['rids'])
                        cc['common_D4']+=len(ix)
                    else:
                        for k,M in mem.items():
                            ix=np.array([g[k] for g in row['tickets']],int);y=label(bl['pre'][ix]>0,np.array([truth[j] for j in ix]))
                            ids=np.asarray(row['ids'])[ix];used=M['wave']==w
                            assert np.array_equal(M['root'][used],ids) and np.array_equal(M['y'][used],y) and y.tolist()==r['arms'][k]['y']
                            purchases[k]+=len(y);cc[k+'_pair_steps']+=r['arms'][k]['pair_steps'];cc[k+'_old_logical_steps']+=r['arms'][k]['logical_steps']
                            if w in (2,5):
                                ix2=M['wave']<=w;H={j:M[j][ix2] for j in ('h','l','x','y','wave','root')};H['W']=M['Ws'][w+1]
                                cand=refits(H,C['online_ridge']);peak=max(peak,float(cand['peak']));cc['distinct_refits']+=len(cand['kind'])
                                np.savez_compressed(HIST/f'{i}_{b}_{k}_{w+1}.npz',**H,**{j:v for j,v in cand.items() if j!='peak'})
                    bl=None
        assert b==7 and w==5
        save(HIST/f'{i}.json',dict(i=i,purchases=purchases,counts=cc,peak=peak));print('bound',i,cc,flush=True)
    except Exception:
        (HIST/f'{i}_failure.txt').write_text(traceback.format_exc(),encoding='utf8');raise
def main():
    assert read(last.EV/'exit.json')['complete'] and read(last.R/'report'/'exit.json')['complete'];HIST.mkdir();st=time.monotonic();ok=False
    files=[Path(__file__),E/'contract.json',E/'base364.py',ROOT/'src/rfl_conditional_bundle_credit_v364/__init__.py',
        last.EV/'exit.json',last.R/'report'/'exit.json',*(last.EV/f'{i}.jsonl.gz' for i in C['sources']),*last.EV.glob('*_memory.npz')]
    save(HIST/'start.json',dict(utc=old.m.utc(),pins=pin(files)))
    try:
        with ProcessPoolExecutor(max_workers=4) as p0:list(p0.map(one,C['sources']))
        ok=True
    finally:
        done=[i for i in C['sources'] if (HIST/f'{i}.json').exists()];cc=Counter();paid=Counter()
        for i in done:
            row=read(HIST/f'{i}.json');cc.update(row['counts']);paid.update(row['purchases'])
        save(HIST/'exit.json',dict(complete=ok and len(done)==8,done=done,counts=cc,paid=paid,seconds=time.monotonic()-st))
if __name__=='__main__':main()
