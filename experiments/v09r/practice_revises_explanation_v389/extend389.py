"""Increase precision on rare, contrary feedback without using results to choose test sites."""
from arena389 import *
from pairing389 import dat,allocate
from learner389 import Sparse,matrix
from policy389 import PublicPolicy
import argparse,traceback
from concurrent.futures import ProcessPoolExecutor
def worker(args):
    i,r,orig,pairs,cfg,size=args;B.setup_cpu();d=r/str(i);d.mkdir();s=Study(i,cfg,r/'runtime')
    # Source/history frozen public forecasts; no warm, train or old-bank scoring.
    pp={k:PublicPolicy(orig,i,k) for k in K};s.p4={k:p.p.v4 for k,p in pp.items()};s.ref={k:p.p.lib for k,p in pp.items()};s.anchor={k:p.p.b for k,p in pp.items()};s.ad7={k:p.p.ok7 for k,p in pp.items()};s.old={k:p.p.m for k,p in pp.items()}
    sham=read(pairs/str(i)/'sham_fit.json')['models'];md={};tot=Counter()
    for k,p in pp.items():
        z=Sparse(True,cfg['ridge'],cfg['n_terms']);z.co=sham[k];md[k]=dict(**p.b.h,sham=z)
    for j in range(cfg['blind_panels']):
        b=orig/str(i)/f'{j:03}_blind';dd=d/f'{j:03}_blind';dd.mkdir();raw=dat(b/'issued.npz');primary=read(b/'requests.json')
        roots=allocate(s,cfg,j);plans=[];known={}
        for ik,k in enumerate(K):
            rng=np.random.default_rng(38954387+997*i+113*j+17*ik);t=k+'_';skip={v['i'] for v in primary if v['k']==k};ids=raw[t+'id'];allowed=raw[t+'allow'];eligible=[l for l in range(len(ids)) if l not in skip];sa=rng.permutation(eligible)[:size];pred0=md[k]['sham'].predict(raw[t+'t'],raw[t+'goal'],raw[t+'nom'],raw[t+'v_old'])
            for l in sa:
                root,_,q1,q2=map(int,raw[t+'ky'][l]);assert root in roots
                # first_default{0..3} are bank columns 9..12, from the original prefix.
                nom0=int(np.argmax(raw[t+'t'][l,9:13]));u=int(rng.choice([a for a in range(4) if a!=nom0]));a=int(rng.choice(np.flatnonzero(allowed[l])))
                plans.append(dict(k=k,i=int(l),root=root,g=int(raw[t+'goal'][l]),a=a,q1=q1,q2=q2,q0=u,nom0=nom0))
                known[k,int(l)]={r:float(raw[t+'v_'+r][l,a]) for r in ('old','point','linked')};known[k,int(l)]['sham']=float(pred0[l,a])
        save(dd/'interventions.json',plans);allkeys=set();ob={};presteps=0
        for f in plans:
            u=f['q0'];root=f['root'];q1=f['q1'];q2=f['q2'];a=f['a'];ky=(root,u,q1,q2)
            if ky not in ob:
                ob[ky]=s.open_prefix(root,(u,q1,q2));presteps+=len(ob[ky][1])
            o,q,e=ob[ky];f['o1']=o;f['q1_actual_sub']=q;f['e1']=e;f['reached']=len(o)==4
            for v in (-1,u):
                for x in (-1,a):allkeys.add((root,v,q1,q2,x))
        for k in K:
            rr=[f for f in plans if f['k']==k and f['reached']]
            if not rr:continue
            g=np.array([f['g'] for f in rr]);tt,nom,old,allow,*_=s.anchor_values(k,[f['o1'] for f in rr],[f['q1_actual_sub'] for f in rr],[f['e1'] for f in rr],g)
            vv=dict(old=old,**{r:m.predict(tt,g,nom,old) for r,m in md[k].items()})
            for l,f in enumerate(rr):
                ix=f['i'];a=f['a'];f['pred']={r:[known[k,ix][r],float(v[l,a])] for r,v in vv.items()};f['same_menu']=bool(allow[l,a]);f['default1']=bool(a==nom[l]);rule=s.old[k].cards.get(oldkey(f['g'],a))
                f['old_sides']=None if rule is None else [bool(side(tx.reshape(1,-1)[:,:38],rule)[0]) for tx in (raw[k+'_t'][ix],tt[l])]
        save(dd/'forecasts.json',plans) # endpoints opened only after this seal
        with gzip.open(b/'actual_routes.jsonl.gz','rt',encoding='utf8') as f:pool={tuple(ky):(bits,tr,rc) for ky,bits,tr,rc in map(json.loads,f) if tuple(ky) in allkeys}
        ex=pairs/str(i)/f'{j:03}_additional.jsonl.gz'
        with gzip.open(ex,'rt',encoding='utf8') as f:
            for ky,bits,tr,rc in map(json.loads,f):
                if tuple(ky) in allkeys:pool[tuple(ky)]=bits,tr,rc
        missing=sorted(allkeys-set(pool));tot.update(unique_requested=len(allkeys),reused=len(allkeys)-len(missing),new_routes=len(missing),preview_steps=presteps)
        with gzip.open(dd/'additional.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
            for ky in missing:
                v,tr,rc=s.factorial_route(ky[0],ky[1:]);pool[ky]=(v,tr,rc);tot['new_steps']+=len(tr);f.write(json.dumps([ky,v,tr,rc],separators=(',',':'))+'\n')
        ans=[]
        for f in plans:
            root=f['root'];x=f['a'];g=f['g'];k=f['k'];ix=f['i'];raws=[];cost=0
            for u in (-1,f['q0']):
                ky=(root,u,f['q1'],f['q2']);z0,tr,rc=pool[ky+(-1,)];za,ta,ra=pool[ky+(x,)]
                assert tr[:3]==ta[:3] and rc[:3]==ra[:3] and (len(tr)<=3 or tr[3][:2]==ta[3][:2]);raws.append([z0,za]);cost+=len(tr)+len(ta)
                o,q,e=receipt_arrays(tr,rc)
                if u<0:assert np.array_equal(encode([o],[q],[e])[0],raw[k+'_t'][ix]) and o[0][9]==f['nom0']
                else:assert (o,q,e)==(f['o1'],f['q1_actual_sub'],f['e1'])
            ans.append(dict(k=k,root=root,raw=raws,y=[signY(a,b,g) for a,b in raws],steps=cost));tot[k+'_tickets']+=1;tot[k+'_logical_steps']+=cost
        save(dd/'effect_feedback.json',ans);s.free(dict(ids=roots))
    return tot
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');q=ap.parse_args();orig=E/('wire1' if q.wire else 'run1');pair=E/('pair_wire1' if q.wire else 'pair1');assert read(pair/'exit.json')['complete'];cfg=read(orig/'start.json')['cfg'];cap=8 if q.wire else 64;r=E/('extra_wire1' if q.wire else 'extra1');r.mkdir();(r/'runtime').mkdir();files=[E/'MEASURE.md',Path(__file__),E/'pairing389.py',E/'policy389.py',orig/'train_end.json',pair/'predictions_sealed.json'];save(r/'start.json',dict(utc=utc(),cap=cap,pins=B.pin(files)));ok=False;co=Counter()
    try:
        with ProcessPoolExecutor(max_workers=len(cfg['sources'])) as ex:
            for v in ex.map(worker,[(i,r,orig,pair,cfg,cap) for i in cfg['sources']]):co.update(v)
        ok=True
    finally:save(r/'exit.json',dict(complete=ok,utc=utc(),physical=co))
if __name__=='__main__':main()
