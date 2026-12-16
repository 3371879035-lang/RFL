"""The negative control preserves all observations and labels; only the identity of corresponding roots is altered."""
from arena389 import *
from learner389 import Sparse,pick,matrix
from concurrent.futures import ProcessPoolExecutor
import time,traceback,argparse,os
def dat(s):
    with np.load(s,allow_pickle=False) as f:return {n:f[n] for n in f.files}
def training(p,k,jj):
    key=k+'_';cs=['t0','t1','e0','e1','b0','b1','y0','y1','g','a'];ff=dat(p/'historical_practice.npz')
    rows=list(zip(*(ff[key+n] for n in cs))) if key+'a' in ff else []
    ids=list(ff[key+'root']) if key+'root' in ff else []
    for j in range(jj):
        d=p/f'{j:03}_practice'
        with np.load(d/'issued.npz') as fr:t=fr[key+'t'];nom=fr[key+'nom']
        req=read(d/'hypothesis_predictions.json');z=read(d/'quad_feedback.json');assert len(req)==len(z)
        for v,e in zip(req,z):
            if v['k']!=k or not v['reached']:continue
            assert v['root']==e['root'] and v['k']==e['k'];l=v['i'];a=v['a'];rows.append((t[l],v['t1'],nom[l]!=a,not v['default1'],*v['pred']['old'],*e['y'],v['g'],a));ids.append(v['root'])
    assert len(ids)==len(set(map(int,ids)))
    return np.array(ids),tuple(np.asarray(u) for u in zip(*rows))
def maps(ids,data,rng):
    g,a=data[-2:];p=np.arange(len(g));groups=np.stack((g,a,data[2],data[3]),1);counts=[]
    for group in np.unique(groups,axis=0):
        ix=np.flatnonzero((groups==group).all(1));ix=rng.permutation(ix);p[ix]=np.roll(ix,1);counts.append(len(ix))
    assert np.array_equal(np.sort(p),np.arange(len(p))) and np.array_equal(groups,groups[p])
    return p
def fit(args):
    i,cfg,r,orig,cut=args;B.setup_cpu();p=orig/str(i);d=r/str(i);d.mkdir();src=read(p/'frozen.json');rows={};fits={};per={}
    for m,k in enumerate(K):
        ids,data=training(p,k,cut);ref=Sparse(True,cfg['ridge'],cfg['n_terms']);ref.fit(*data)
        assert json.loads(json.dumps(ref.co))==src[k]['hypotheses']['linked']
        ix=maps(ids,data,np.random.default_rng(38993619+i*131+m));fd=[v[ix] if j in (1,3,5,7) else v for j,v in enumerate(data)]
        sham=Sparse(True,cfg['ridge'],cfg['n_terms']);sham.fit(*fd);fits[k]=sham.co;rows[k]=dict(n=len(ids),different=int((ix!=np.arange(len(ix))).sum()),same=len(ids)-int((ix!=np.arange(len(ix))).sum()))
        per[k+'_natural_root']=ids;per[k+'_sham_other_root']=ids[ix]
    save(d/'sham_fit.json',dict(counts=rows,models=fits));dump(d/'correspondence.npz',per)
    for j in range(cfg['blind_panels']):
        dd=p/f'{j:03}_blind';raw=dat(dd/'issued.npz');hyp=read(dd/'hypothesis_predictions.json');ar={};quad=[]
        for k in K:
            t=k+'_';sham=Sparse(True,cfg['ridge'],cfg['n_terms']);sham.co=fits[k]
            pred=sham.predict(raw[t+'t'],raw[t+'goal'],raw[t+'nom'],raw[t+'v_old']);cmd=pick(pred,raw[t+'allow']);ar[t+'v']=pred;ar[t+'a']=cmd;ar[t+'root']=raw[t+'id'];ar[t+'ky']=raw[t+'ky']
            for h in hyp:
                if h['k']!=k:continue
                v=None
                if h['reached']:
                    a=h['a'];correct=sham.co.get(f"{h['g']}:{a}");p1=h['pred']['old'][1]
                    if correct:p1+=float((matrix(np.asarray(h['t1']).reshape(1,-1),correct['terms'])@np.asarray(correct['w']))[0])
                    v=[float(pred[h['i'],a]),0. if h['default1'] else float(np.clip(p1,-1.,1.))]
                quad.append(dict(k=k,root=h['root'],a=h['a'],pred=v))
        dump(d/f'{j:03}_before.npz',ar);save(d/f'{j:03}_quad_before.json',quad)
    return rows
def allocate(s,cfg,j):
    # Identical public root allocation & native world setup as DispatchStudy.frame; no need to repeat the upstream simulation.
    n=cfg['phases']['blind']//6;out=[]
    for side0 in (0,1):
        regs=[s.s.arena.allocate(cfg['starts']['blind']+side0*cfg['side']+z*cfg['stride']+j*n,n,reg) for z,reg in enumerate(('A','B','C'))]
        ids=[i for tri in zip(*regs) for i in tri];s.s.modes.update(zip(ids,B.old.m.old.prev.prev.old.old.prev.slots(s.seed*53+137*(2*list(cfg['phases']).index('blind')+side0)+997*j,len(ids)),strict=True))
        if side0:
            for i in ids:s.s.arena.specs[i]=B.legacy_tight(s.s.arena.specs[i])
        out+=ids
    return set(out)
def realize(args):
    i,cfg,r,orig,cut=args;B.setup_cpu();p=orig/str(i);d=r/str(i);s=None;tot=Counter()
    for j in range(cfg['blind_panels']):
        dd=p/f'{j:03}_blind';aq=dat(d/f'{j:03}_before.npz');raw=dat(dd/'issued.npz');readout={}
        with gzip.open(dd/'actual_routes.jsonl.gz','rt',encoding='utf8') as f:pool={tuple(key):(b,tr,rc) for key,b,tr,rc in map(json.loads,f)}
        allkeys={tuple(map(int,ky))+(int(a),) for k in K for ky,a in zip(aq[k+'_ky'],aq[k+'_a'])};missing=sorted(allkeys-set(pool));tot['unique_sham_paths']+=len(allkeys);tot['matched_existing']+=len(allkeys)-len(missing)
        if s is None and missing:s=Study(i,cfg,r/'native_runtime')  # restores only source and world; no boot, training, or previous bank execution
        roots=allocate(s,cfg,j) if missing else set()
        with gzip.open(d/f'{j:03}_additional.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
            for ky in missing:
                assert ky[0] in roots;v,tr,rc=s.factorial_route(ky[0],ky[1:]);_,tr0,rc0=pool[ky[:-1]+(-1,)];assert tr[:3]==tr0[:3] and tr[3][:2]==tr0[3][:2] and rc[:3]==rc0[:3]
                pool[ky]=(v,tr,rc);f.write(json.dumps([ky,v,tr,rc],separators=(',',':'))+'\n');tot['new_routes']+=1;tot['new_steps']+=len(tr)
        if missing:s.free(dict(ids=roots))
        for k in K:
            t=k+'_';ys=[];bs=[];cost=0
            for ky,a,g in zip(aq[t+'ky'],aq[t+'a'],raw[t+'goal']):
                key=tuple(ky);b=pool[key+(-1,)][0];v,tr,_=pool[key+(int(a),)];bs.append(v);ys.append(signY(b,v,g));cost+=len(tr)
            readout[t+'y']=np.asarray(ys,int);readout[t+'bits']=np.asarray(bs,int);tot[k+'_logical_action_steps']+=cost
        dump(d/f'{j:03}_actual.npz',readout)
    return tot
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');a=ap.parse_args();orig=E/('wire1' if a.wire else 'run1');r=E/('pair_wire1' if a.wire else 'pair1');r.mkdir();(r/'native_runtime').mkdir();cfg=read(orig/'start.json')['cfg'];end=read(orig/'exit.json');assert end['complete'];cut=end['waves']//cfg['refit']*cfg['refit'];ss=cfg['sources'];args=[(i,cfg,r,orig,cut) for i in ss]
    files=[E/'PAIRING.md',Path(__file__),E/'learner389.py',E/'arena389.py',orig/'start.json',orig/'train_end.json'];save(r/'start.json',dict(utc=utc(),practice_through_wave=cut,pins=B.pin(files)));ok=False;tot=Counter()
    try:
        with ProcessPoolExecutor(max_workers=len(ss)) as ex:
            counts=list(ex.map(fit,args));save(r/'predictions_sealed.json',dict(utc=utc(),counts=counts))
            for co in ex.map(realize,args):tot.update(co)
        ok=True
    finally:save(r/'exit.json',dict(complete=ok,utc=utc(),actual=tot))
if __name__=='__main__':main()
