"""Stored-only readout: recover effects, practice, retention and the two actually executed routes."""
from pathlib import Path
import sys,csv,json,gzip
import numpy as np
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
E=Path(__file__).resolve().parent;R=E/'run1';O=R/'report'
def read(p):return json.loads(p.read_bytes())
def save(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8')
def load(p):
    with np.load(p,allow_pickle=False) as f:return dict(f)
C=read(E/'contract.json');K=C['histories'];AR=C['methods']
def csvout(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def signed(a,b,g):return np.where((a&~b)!=0,-1,(g&b&~a)!=0).astype(int)
def sumkeys(rows,dims,vals):
    ret=defaultdict(Counter)
    for r in rows:ret['/'.join(str(r[k]) for k in dims)].update({k:r[k] for k in vals})
    return dict(ret)
def data(p,pairs):
    f=load(p/'before.npz');d=load(p/'actions.npz');raw=load(p/'raw.npz');m=read(p/'done.json')
    ii=raw['rows'];roots=f['root'][ii];rr={int(r):n for n,r in enumerate(roots)};y=np.zeros(len(f['root']),int)
    assert len(roots)==len(rr) and np.array_equal(signed(raw['z0'],raw['z1'],f['goal'][ii]),raw['y'])
    if pairs:
        slots=np.full((len(ii),2),-1,int);ss=np.zeros(slots.shape,int)
        with gzip.open(p/'routes.jsonl.gz','rt',encoding='utf8') as stream:
            for line in stream:
                t=json.loads(line)
                if t['ev']!='path' or t['r'] not in rr:continue
                j=rr[t['r']];v=int(t['slot'] is not None);assert slots[j,v]==-1
                slots[j,v]=t['z'];ss[j,v]=len(t['tr'])
        assert np.array_equal(slots,np.column_stack([raw['z0'],raw['z1']])) and np.array_equal(ss,np.column_stack([raw['n0'],raw['n1']]))
    y[ii]=raw['y'];return f,d,raw,y,m
def score(a,ref,q,qref,y,scope=None):
    scope=np.ones(len(y),bool) if scope is None else scope
    dd=(a.astype(int)-ref.astype(int))*y
    fixed=int(((dd>0)&scope).sum());harmed=int(((dd<0)&scope).sum());reads=int((q&scope).sum());refreads=int((qref&scope).sum())
    return dict(n=int(scope.sum()),informative=int((scope&(y!=0)).sum()),reads=reads,refreads=refreads,changed=int((scope&(a!=ref)).sum()),fixed=fixed,harmed=harmed,gross=fixed-harmed,ticks=40*(fixed-harmed)-(reads-refreads))
def evidence(p,k,arm,mass,d,raw,y,book,ph):
    q=mass[k+'_'+arm+'_ask'];e=mass[k+'_'+arm+'_added'];pre=k+'_'+arm+'_';a=d[k+'_'+arm];ref=mass[k+'_a0'];choice=mass[k+'_a']
    assert np.array_equal(a[~q],ref[~q]) and np.array_equal(a[q],choice[np.flatnonzero(q),d['notice'][q]-3]);assert not (e&~mass[pre+'declines']).any()
    assert np.array_equal(q,e|mass[k+'_common']) and not (e&mass[k+'_common']).any()
    sw=q&(a!=ref);delta=(a.astype(int)-ref.astype(int))*y
    z=mass[k+'_z'];m0=mass[k+'_m0'];X=z[sw]
    book[0]+=X.T@X;book[1]+=X.T@(delta[sw]-m0[sw]);book[2]+=int(sw.sum());book[3]+=int((sw&(delta!=0)).sum())
    steps=np.zeros(len(q),int);steps[raw['rows']]=raw['n0']+raw['n1']
    return dict(paid=int(q.sum()),extra=int(e.sum()),paid_steps=int(steps[q].sum()),extra_steps=int(steps[e].sum()),extra_switch=int((e&sw).sum()),
                extra_good=int((e&(delta>0)).sum()),extra_bad=int((e&(delta<0)).sum()),extra_neutral=int((e&(delta==0)).sum()),switched=int(sw.sum()),nz=int((sw&(delta!=0)).sum()))
def worker(args):
    path,i,waves,panels=args;world=Path(path)/str(i);practice=[];adopt=[];blind=[];field=[];alias=[];detailed=[];proof=[];cost=Counter();bcost=Counter()
    state=load(world/'initial.npz');books={(k,a):[np.eye(35)*C['ridge'],np.zeros(35),0,0] for k in K for a in AR}
    same=set();selected_before=[];outsteps=0
    for w in range(waves+1):
        terminal=w==waves
        ps=[('blind',j) for j in range(panels)] if terminal else [('field',0),('practice',0),('practice',1),('trial',0)]
        entry=load(world/('frozen.npz' if terminal else f'{w:03}_entry.npz'))
        for name,arr in state.items():assert np.array_equal(entry[name],arr),name
        for ph,j in ps:
            target=world/f'{w:03}_{ph}_{j}'
            if ph=='trial':
                dm=read(target/'done.json');m=dm['metrics'];cost.update(dm['physical'])
                snap=load(world/f'{w:03}_fit1.npz');choice=read(world/f'{w:03}_adopt.json');newstate={n:v.copy() for n,v in snap.items()}
                for k in K:
                    for a in AR:
                        for live,new in [('live','new'),('global','newglobal')]:
                            tag=k+'_'+a+'_';diff=m[tag+new]['ticks']-m[tag+live]['ticks'];assert choice[tag+live]==diff
                            if diff>0:newstate[tag+live]=snap[tag+new]
                            adopt.append(dict(source=i,wave=w,k=k,model=a+'_'+live,delta=diff,kept=int(diff>0)))
                    tag=k+'_reply_';diff=m[tag+'new']['ticks']-m[tag+'live']['ticks'];assert choice[tag+'live']==diff
                    if diff>0:
                        for v in ['response','gate']:newstate[tag+'live_'+v]=snap[tag+'new_'+v]
                    adopt.append(dict(source=i,wave=w,k=k,model='reply_live',delta=diff,kept=int(diff>0)))
                state=newstate;continue
            f,d,raw,y,done=data(target,ph in ('practice','blind'))
            (bcost if terminal else cost).update(done['physical']);n=len(y);zero=np.zeros(n,bool)
            if ph=='practice':
                roots=set(map(int,f['root'][raw['rows']]));assert len(roots)==len(raw['rows']) and not roots&same;same.update(roots)
                assert np.array_equal(np.flatnonzero(d['notice']>=3),raw['rows'])
                fit=load(world/f'{w:03}_fit{j}.npz')
                for k in K:
                    mats=[f[k+'_'+a+'_added'] for a in AR[1:]]
                    for st in range(0,n,C['slate']):
                        sl=slice(st,st+C['slate']);ns=[int(t[sl].sum()) for t in mats];assert ns[0]==ns[1]==ns[2] and ns[0]<=1
                    for a in AR:
                        tag=k+'_'+a+'_';b=books[k,a];rec=evidence(target,k,a,f,d,raw,y,b,ph)
                        assert np.allclose(b[0],fit[tag+'A'],rtol=0,atol=1e-8) and np.allclose(b[1],fit[tag+'r'],rtol=0,atol=1e-9)
                        assert np.allclose(np.linalg.solve(b[0],b[1]),fit[tag+'new'],rtol=0,atol=1e-8)
                        assert np.array_equal(fit[tag+'counts'][:2],b[2:])
                        practice.append(dict(source=i,wave=w,panel=j,k=k,model=a,**rec))
                continue
            if ph=='blind':
                audit=load(target/'audit_only.npz')['notice'];assert np.all((d['notice']<0)|(d['notice']==audit))
            for k in K:
                anchor=d[k+'_inherited'];base=f[k+'_a0'];qi=f[k+'_inherit_ask'];labels=[a+'_live' for a in AR]+['reply_live','reply_live_never','inherited','never']
                if ph=='blind':labels+= [a+'_global' for a in AR]+[a+'_new' for a in AR]+[a+'_yoked' for a in AR]+['reply_new','reply_new_never']
                for lab in labels:
                    tag=k+'_'+lab;q=f[tag+'_ask'];cmd=d[tag];reply=lab.startswith('reply_');rn='new' if '_new' in lab else 'live'
                    ba=f[k+'_reply_'+rn+'_a0'] if reply else base;aa=f[k+'_reply_'+rn+'_a'] if reply else f[k+'_a']
                    assert np.array_equal(cmd[~q],ba[~q]) and np.array_equal(cmd[q],aa[np.flatnonzero(q),d['notice'][q]-3])
                    if lab.endswith('_yoked'):
                        other=f[k+'_'+lab[:-6]+'_live_ask']
                        for st in range(0,n,C['slate']):assert q[st:st+C['slate']].sum()==other[st:st+C['slate']].sum()
                    r1=score(cmd,base,q,zero,y);assert r1['ticks']==done['metrics'][tag]['ticks']
                    ri=score(cmd,anchor,q,qi,y);ro=score(cmd,anchor,q,qi,y,q&~qi);drop=score(cmd,anchor,q,qi,y,~q&qi)
                    br=score(cmd,ba,q,zero,y);bb=score(ba,base,zero,zero,y);assert br['ticks']+bb['ticks']==r1['ticks']
                    rz=dict(source=i,wave=w,panel=j,k=k,model=lab,ordinary=done['physical']['opened'],eligible=n,informative=ri['informative'],reads=r1['reads'],inherit_reads=ri['refreads'],gross=r1['gross'],ticks=r1['ticks'],relative_gross=ri['gross'],relative_ticks=ri['ticks'],new_query=ro['n'],new_fixed=ro['fixed'],new_harmed=ro['harmed'],new_raw=ro['gross'],new_ticks=ro['ticks'],dropped=drop['n'],drop_ticks=drop['ticks'],free_gain=bb['gross'],lookup_gain=br['gross'],lookup_ticks=br['ticks'])
                    (blind if terminal else field).append(rz)
                    if terminal and lab in ['test_live','reply_live']:
                        for label,sel in [('reopened',~qi&q),('dropped',qi&~q),('both',qi&q),('neither',~qi&~q)]:
                            detailed.append(dict(source=i,panel=j,k=k,model=lab,scope=label,**score(cmd,anchor,q,qi,y,sel)))
                        change=(cmd.astype(int)-anchor.astype(int))*y
                        for sign in [1,-1]:
                            ix=np.flatnonzero(~qi&q&(change==sign))
                            if len(ix):
                                a=int(ix[0]);proof.append(dict(source=i,panel=j,k=k,model=lab,root=int(f['root'][a]),paid_announcement=int(d['notice'][a]),old_action=int(anchor[a]),new_action=int(cmd[a]),goal=int(f['goal'][a]),two_terminal=[int(raw['z0'][a]),int(raw['z1'][a])],realized=sign))
    return practice,adopt,field,blind,detailed,cost,bcost,proof

def main():
    res=read(R/'exit.json');assert res['complete'];O.mkdir();w=res['waves'];merged=[[] for _ in range(5)];co=Counter();fin=Counter();wits=[]
    with ProcessPoolExecutor(max_workers=8) as pool:
        for rr in pool.map(worker,((str(R),i,w,C['blind_panels']) for i in C['sources'])):
            for arr,v in zip(merged,rr[:5]):arr+=v
            co.update(rr[5]);fin.update(rr[6]);wits+=rr[7]
    assert co==Counter(res['training']) and fin==Counter(res['blind'])
    pa,ad,field,blind,detail=merged
    for name,rr in zip(['practice','adoption','field','blind','where'],merged):csvout(O/(name+'.csv'),rr)
    vals=[v for v in blind[0] if v not in ('source','wave','panel','k','model')]
    groups=lambda rr:sumkeys(rr,['k','model'],vals)
    save(O/'summary.json',dict(complete=True,waves=w,seconds=read(R/'training_end.json')['seconds'],practice=sumkeys(pa,['k','model'],list(pa[0])[5:]),adoption=sumkeys(ad,['k','model'],['kept']),field=groups(field),blind=groups(blind),sources=sumkeys(blind,['source','k','model'],vals),reopened_detail=sumkeys(detail,['k','model','scope'],list(detail[0])[5:]),physical_train=co,physical_blind=fin))
    save(O/'witnesses.json',wits)
if __name__=='__main__':main()
