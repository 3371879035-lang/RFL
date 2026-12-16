"""Train acquisition credit only from the archived uniform arm and new A receivers, not held policies."""
from base362 import *
from analyze361b import desc,independent_book,near,effect
from rfl_practice_transfer_credit_v362 import features,branch_credit,append_history,empty_history

def encode_receivers(raw,m,s,sc,pr):
    xx=raw['phi'];q=raw['q'];pre=q[:,2]-q[:,0]+xx@m.theta
    d=raw['desc'].copy();d[:,-2]=pre;d[:,-1]=np.maximum(0,(xx*(xx@m.P)).sum(1))**.5
    full=[]
    for off in range(0,len(xx),384):
        ix=slice(off,off+384)
        _,_,v,_=alternatives(sc,dict(z=d[ix],x=s['x'],pre=pre[ix],u=s['u'],e=s['e'],b=influence(xx[ix],s['phi'],m.P)))
        full.append(v)
    f=np.concatenate(full);ok=(pre>0)==(f>0)
    h,l=pr.read(design(d[ok],pre[ok],f[ok]))
    y=label(pre[ok]>0,raw['u'][ok]);return dict(h=h,base=l[:,2]-l[:,0],y=y,rid=raw['root'][ok],orig=(pre[ok]>0))
def receipt_arrays(seal,bl,m):
    js,sel,a,xx,q,m0=independent_book(seal,bl);pre=m0+xx@m.theta;near(seal['pre'],pre)
    d=desc(seal,bl,js,q,pre,np.maximum(0,(xx*(xx@m.P)).sum(1))**.5).astype('f')
    return sel,xx,pre,d
def work(i):
    try:
        setup_cpu();sc,pr=models(i);raw={}
        for ph in ('teachA','checkB'):
            with np.load(RE/f'{i}_{ph}.npz') as data:raw[ph]={k:data[k] for k in data}
        cols={k:[] for k in ('features','local','classes','base','h','root','bout','wave','groupsize','pair_steps')}
        banks={k:[] for k in raw};joint=[];m=s=bl=None;inputs={};total=0;seen_wave=0
        with gzip.open(prev361.R/f'{i}.jsonl.gz','rt',encoding='utf8') as stream:
            for ln in stream:
                # The old try and blind payloads play no role, including in sample selection.
                if '"ph":"blind"' in ln[:65] or '"ph":"try"' in ln[:65] or ln.startswith('{"ev":"retain"'):continue
                row=json.loads(ln);ev=row['ev']
                if ev=='open':bl=dict(row,index={r:j for j,r in enumerate(row['ids'])})
                elif ev=='arrive':bl['arrival']=row
                elif ev in ('buy_seal','challenge_seal'):
                    b=row['bout'];t=row['anchor']
                    if ev=='buy_seal':
                        m=state(i,t);hist=empty_history()
                        with np.load(prev361.R/f'{i}_{b}_responses.npz') as d:WW=d['U'].copy()
                    sel,xx,pre,d=receipt_arrays(row,bl,m)
                    if ev=='buy_seal':ix=np.array(row['paid'],int)
                    else:
                        w=row['wave'];f=np.array(row['full'])
                        rr=dict(z=d,x=s['x'],pre=pre,u=s['u'],e=s['e'],b=influence(xx,s['phi'],m.P))
                        _,_,check,_=alternatives(sc,rr);near(f,check)
                        pub=design(d,pre,f);h,l=pr.read(pub)
                        ok=(pre>0)==(f>0);F=features(pub,h,l,ok,WW[w],hist,C['online_ridge'])
                        ix=np.array([x['U'] for x in row['tickets']],int)
                    bl.update(sel=sel,ix=ix,order=row['ids'],offers=row['offer'],wanted={row['ids'][j] for j in ix},
                        bg={},real={},steps={})
                elif ev=='path' and bl is not None:
                    rid=row['r']
                    if rid not in bl['wanted']:continue
                    j=bl['sel'][rid]
                    if row['slot'] is None:bl['bg'][rid]=(row['z'],len(row['tr']))
                    elif row['slot']==[1,bl['offers'][j]]:
                        bg,n=bl['bg'][rid];bl['real'][j]=effect(bg,row['z'],bl['goal'][bl['index'][rid]]);bl['steps'][j]=n+len(row['tr'])
                elif ev=='support':
                    u=np.array([bl['real'][j] for j in ix]);assert u.tolist()==row['u']
                    s=dict(x=d[ix],phi=xx[ix],u=u,e=u-pre[ix])
                    inputs={k:encode_receivers(v,m,s,sc,pr) for k,v in raw.items()}
                    for k,rs in inputs.items():
                        assert len(rs['rid']) and not set(rs['rid'])&set(bl['order'])
                        np.savez_compressed(TE/f'{i}_{b}_{k}_readout.npz',**rs)
                    bl=None
                elif ev=='experience_update':
                    assert row['wave']==w and row['bout']==b
                    paid=np.array([bl['real'][j] for j in ix])
                    y=label(pre[ix]>0,paid);assert y.tolist()==row['arms']['U']['y']
                    rowids=[bl['order'][j] for j in ix];step=[bl['steps'][j] for j in ix]
                    for k,v in [('features',F[ix]),('classes',y),('local',(y>0).astype('d')),('root',rowids),
                            ('base',l[ix]),('h',h[ix]),('bout',[b]*len(ix)),('wave',[w]*len(ix)),
                            ('groupsize',[len(g['group']) for g in current_tickets]),('pair_steps',step)]:
                        cols[k].append(np.asarray(v))
                    # All clones start at the same genuine prefix; no sibling ticket or future experience.
                    alternatives_W=[]
                    for j,truth in zip(ix,y):
                        one=append_history(hist,h[j:j+1],l[j:j+1],np.array([truth]))
                        W,_=adapt(*one,C['online_ridge']);alternatives_W.append(W)
                    for k,rs in inputs.items():
                        ans=branch_credit(rs['h'],rs['base'],rs['y'],WW[w],alternatives_W+[WW[w+1]])
                        n=len(rs['y'])
                        banks[k].append(np.column_stack((np.full(len(ix),n,int),ans[:-1])))
                        joint.append(dict(bank=k,bout=b,wave=w,n=n,purchases=len(ix),
                            sum_single=int(ans[:-1,-1].sum()),joint=int(ans[-1,-1]),joint_changed=int(ans[-1,0])))
                    hist=append_history(hist,h[ix],l[ix],y)
                    assert len(hist[2])==row['arms']['U']['n']
                    total+=len(ix);seen_wave+=1;bl=None
                if ev=='challenge_seal':current_tickets=row['tickets']
        assert seen_wave==len(C['origins'])*C['waves']
        allcols={k:np.concatenate(v) for k,v in cols.items()}
        assert len(np.unique(allcols['root']))==total
        np.savez_compressed(TE/f'{i}_paid.npz',**allcols)
        for k,vs in banks.items():np.savez_compressed(TE/f'{i}_{k}_credits.npz',n_changed_better_worse_net=np.concatenate(vs))
        save(TE/f'{i}.json',dict(i=i,paid=total,waves=seen_wave,joint=joint))
        print('credit complete',i,total,flush=True)
    except Exception:
        (TE/f'{i}_failure.txt').write_text(traceback.format_exc(),encoding='utf8');raise
def main():
    assert read(RE/'exit.json')['complete'];TE.mkdir();st=time.monotonic();ok=False
    files=[Path(__file__),E/'contract.json',E/'base362.py',ROOT/'src/rfl_practice_transfer_credit_v362/__init__.py',
        RE/'start.json',RE/'exit.json',prev361.R/'start.json',prev361.R/'exit.json',
        *(prev361.R/f'{i}.jsonl.gz' for i in C['sources']),*(prev361.R/f'{i}_{b}_responses.npz' for i in C['sources'] for b in range(8)),
        *(RE/f'{i}_{k}.npz' for i in C['sources'] for k in ('teachA','checkB'))]
    save(TE/'start.json',dict(utc=old.m.utc(),pins=pin(files)))
    try:
        with ProcessPoolExecutor(max_workers=C['workers']) as pool:list(pool.map(work,C['sources']))
        ok=True
    finally:
        done=[i for i in C['sources'] if (TE/f'{i}.json').exists()];n=sum(read(TE/f'{i}.json')['paid'] for i in done)
        ok=ok and done==C['sources'];save(TE/'exit.json',dict(complete=ok,done=done,paid=n,seconds=time.monotonic()-st))
    assert ok
if __name__=='__main__':main()
