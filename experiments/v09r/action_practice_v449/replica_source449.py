"""Same actual entry, new root series and prefix permutation; no change to original source."""
from arena449 import *
def cases_new(i,out,ct):
    ph='replica'
    tag='blind';cfg=rd(E.old.ev.S4/'run1'/'start.json')['cfg'];cfg['seed']=SEED;cfg['starts'][tag]=6560449000000
    S,lib,ip,early,late=E.old.ev.sameC((cfg,out/'world'),i,None);learn={k:E.old.ev.Learner(E.old.ev.V5/'feedback_v405',i,k) for k in 'UT'};prev={k:E.old.ev.oldmodel(i,k) for k in 'UT'}
    for wi in range(3):
        zz=S.panel(tag,wi,84)[0]
        for k in 'UT':
            z=zz[k];ref=E.old.ev.V.public_rule(z,lib[k],ip[k])[0];args=(S,cfg,k,z,ref,tag,wi,early[k],late[k],E.Null());orig=E.Quiet(*args);boards=[old.Lab447(p,*args) for p in old.P0]
            rng=np.random.default_rng(SEED+i*96293+wi*491+int(k=='T')*1223+3*2473)
            for h0 in rng.permutation(np.flatnonzero(z['reach']))[:20]:
                h=int(h0);r,pack=E.old.ordinary(orig,learn[k],z,h,prev[k],rng);ct['arrivals']+=1;ct['failed']+=int(r['failed'])
                if pack is None:continue
                bo,ep=pack;a,*rest=[tuple(map(int,v)) for v in r['opts']];b=next((v for v in rest if v[0]!=a[0]),None)
                if b is None:continue
                rules=sorted((a,b));j=E.Case(orig,r,ep,rules);ties=[];d=[]
                for t in (0,1):
                    ff,rr=j.obs(t,(0,3));ties.append([rr[0]['bit'],rr[3]['bit'],ff['bit']]);d.append(j.confirm(t,3))
                if np.all(E.nn(np.array(d))==0):
                    ct['enrolled']+=1;src=dict(i=i,k=k,w=wi,h=h,root=int(r['rt']),g=r['g'],r=rules,ties=ties,original=E.reduced(bo),x=E.packx(bo,rules,r['g'],ties).tolist(),early_legal=np.asarray(orig.start(h)['legal'],bool).tolist())
                    yield src,[E.Case(z0,r,ep,rules) for z0 in boards]
                for z0 in (orig,*boards):old.clear(z0)
                for z0 in boards:z0.ctrl447.clear()
