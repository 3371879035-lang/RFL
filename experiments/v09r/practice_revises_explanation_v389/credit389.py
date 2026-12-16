from arena389 import *
from pairing389 import training,dat
from learner389 import Sparse,matrix,pick
import argparse
from concurrent.futures import ProcessPoolExecutor
class DropSparse(Sparse):
    def fit(self,t0,t1,en0,en1,b0,b1,y0,y1,g,a,drop):
        for goal in (1,2):
            for act in range(4):
                ix=(g==goal)&(a==act);key=f'{goal}:{act}'
                if not ix.any():continue
                L=t0[ix];R=t1[ix];lh=en0[ix,None];rh=en1[ix,None];both=np.vstack((L,R))
                cuts=[(-1,0)]+[(j,int(v)) for j in range(both.shape[1]) for v in np.unique(both[:,j])[:-1]]
                F=matrix(L,cuts)*lh;G=matrix(R,cuts)*rh
                m,d=(.5,1.5) if self.linked else (1.,1.)
                T=np.vstack(((F+G)*(.5*np.sqrt(m)),(G-F)*(.5*np.sqrt(d))))
                e0=y0[ix]-b0[ix];e1=y1[ix]-b1[ix]
                t=np.r_[.5*np.sqrt(m)*(e0+e1),.5*np.sqrt(d)*(e1-e0)]
                absent=np.flatnonzero(drop[ix])+int(ix.sum());T[absent]=0.;t[absent]=0. # omit only this least-squares row and its linear term; keep mean contribution
                norm=(T*T).sum(0)+self.lam
                use=[0]
                for count in range(self.nterm+1):
                    U=T[:,use];w=np.linalg.solve(U.T@U+self.lam*np.eye(len(use)),U.T@t)
                    if count==self.nterm:break
                    resid=t-U@w;score=np.square(T.T@resid)/norm;score[use]=0
                    if np.max(score)<=1e-14:break
                    use.append(int(np.argmax(score)))
                self.co[key]=dict(terms=[cuts[i] for i in use],w=w.tolist(),n=int(ix.sum()))

def allocpractice(s,cfg,j):
    n=cfg['phases']['practice']//6;allids=set()
    for side0 in (0,1):
        batches=[s.s.arena.allocate(cfg['starts']['practice']+side0*cfg['side']+z*cfg['stride']+j*n,n,reg) for z,reg in enumerate(('A','B','C'))]
        ids=[r for tri in zip(*batches) for r in tri];s.s.modes.update(zip(ids,B.old.m.old.prev.prev.old.old.prev.slots(s.seed*53+137*side0+997*j,len(ids)),strict=True))
        if side0:
            for r in ids:s.s.arena.specs[r]=B.legacy_tight(s.s.arena.specs[r])
        allids.update(ids)
    return allids
def prepare(args):
    i,r,root,cfg=args;B.setup_cpu();p=root/str(i);d=r/str(i);d.mkdir();J=cfg['refit'];snapshot=read(p/f'practice_{J:03}.json');cases={};models={}
    for k in K:
        cand=[]
        for j in range(J):
            b=p/f'{j:03}_practice';inq=read(b/'hypothesis_predictions.json');facts=read(b/'quad_feedback.json')
            for row,out in zip(inq,facts):
                if row['k']!=k or not row['reached'] or row['old_sides'] is None or len(set(row['old_sides']))!=1:continue
                dy=out['y'][1]-out['y'][0]
                if dy==0:continue
                dyhat=row['pred']['old'][1]-row['pred']['old'][0]
                cand.append((abs(dy-dyhat),-row['root'],dict(wave=j,root=row['root'],g=row['g'],a=row['a'],q0=row['q0'],old_sides=row['old_sides'],raw=out['raw'],y=out['y'],old_pred=row['pred']['old'])))
        if not cand:cases[k]=None;continue
        row=max(cand,key=lambda c:c[:2])[2];ids,data=training(p,k,J);full=Sparse(True,cfg['ridge'],cfg['n_terms']);full.fit(*data);assert json.loads(json.dumps(full.co))==snapshot[k]['hypotheses']['linked']
        mask=ids==row['root'];assert mask.sum()==1
        shadow=DropSparse(True,cfg['ridge'],cfg['n_terms']);shadow.fit(*data,mask);row['key']=ky=oldkey(row['g'],row['a']);row['full']=full.co[ky];row['without_contrast']=shadow.co[ky];row['candidate_tickets']=len(cand);cases[k]=row;models[k]=shadow
    save(d/'credit_models.json',cases);tt=Counter()
    for j in range(J,2*J):
        b=p/f'{j:03}_practice';e=dat(b/'issued.npz');out={};pairs=[]
        for k,sh in models.items():
            t=k+'_';nom=e[t+'nom'];g=e[t+'goal'];v=sh.predict(e[t+'t'],g,nom,e[t+'v_old']);a=pick(v,e[t+'allow']);real=e[t+'a_linked'];ii=np.flatnonzero(real!=a)
            valid=e[t+'allow'];delta=np.max(np.where(valid,abs(v-e[t+'v_linked']),0.),axis=1)
            out[t+'shadow_command']=a;out[t+'delta']=delta;out[t+'indices']=ii;tt[k+'_eligible']+=len(real);tt[k+'_prediction_changed']+=int((delta>1e-12).sum());tt[k+'_request_changed']+=len(ii)
            for ix in ii:
                pairs.append(dict(k=k,ky=jj(e[t+'ky'][ix]),i=int(ix),g=int(g[ix]),original=int(real[ix]),no_contrast=int(a[ix]),forecast=jj(e[t+'v_linked'][ix]),shadow_forecast=jj(v[ix]),available=jj(valid[ix])))
        dump(d/f'{j:03}_scope.npz',out);save(d/f'{j:03}_requests.json',pairs)
    return tt
def measure(args):
    i,r,root,cfg=args;p=root/str(i);d=r/str(i);J=cfg['refit'];cost=Counter();s=None
    for j in range(J,2*J):
        b=p/f'{j:03}_practice';issued=dat(b/'issued.npz');qs=read(d/f'{j:03}_requests.json');need={tuple(f['ky'])+(a,) for f in qs for a in (-1,f['original'],f['no_contrast'])}
        with gzip.open(b/'actual_routes.jsonl.gz','rt',encoding='utf8') as ff:z={tuple(ky):(v,tr,rc) for ky,v,tr,rc in map(json.loads,ff) if tuple(ky) in need}
        missing=need-set(z);cost['reused']+=len(z)
        if missing:
            if s is None:B.setup_cpu();s=Study(i,cfg,r/'runtime')
            roots=allocpractice(s,cfg,j)
        with gzip.open(d/f'{j:03}_added.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
            for ky in sorted(missing):
                assert ky[0] in roots;v,tr,rc=s.factorial_route(ky[0],ky[1:]);z[ky]=(v,tr,rc);cost['new_routes']+=1;cost['new_steps']+=len(tr);f.write(json.dumps([ky,v,tr,rc],separators=(',',':'))+'\n')
        if missing:s.free(dict(ids=roots))
        facts=[]
        for rec in qs:
            ky=tuple(rec['ky']);g=rec['g'];k=rec['k'];rr=[z[ky+(a,)] for a in (-1,rec['original'],rec['no_contrast'])];bz,tr,rc=rr[0]
            o,q,e=receipt_arrays(tr,rc);assert np.array_equal(encode([o],[q],[e])[0],issued[k+'_t'][rec['i']])
            for _,t0,r0 in rr:assert t0[:3]==tr[:3] and t0[3][:2]==tr[3][:2] and r0[:3]==rc[:3]
            v,w=[signY(bz,v,g) for v,_,_ in rr[1:]];cost[k+'_better']+=int(v>w);cost[k+'_worse']+=int(v<w);cost[k+'_same']+=int(v==w);cost[k+'_net']+=v-w;facts.append(dict(k=k,root=ky[0],raw=[v for v,_,_ in rr],y=[v,w]))
        save(d/f'{j:03}_consequences.json',facts)
    return cost
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');q=ap.parse_args();orig=E/('wire1' if q.wire else 'run1');r=E/('credit_wire1' if q.wire else 'credit1');cfg=read(orig/'start.json')['cfg'];last=cfg['refit']*2-1;assert all((orig/str(i)/f'{last:03}_practice'/'done.json').is_file() for i in cfg['sources']);r.mkdir();(r/'runtime').mkdir()
    save(r/'start.json',dict(utc=utc(),pins=B.pin([E/'ONE_RECEIPT.md',Path(__file__),E/'pairing389.py',E/'learner389.py',orig/'start.json'])));ok=False;cc=Counter();tot=Counter();args=[(i,r,orig,cfg) for i in cfg['sources']]
    try:
        with ProcessPoolExecutor(max_workers=min(2,len(args))) as ex:
            for v in ex.map(prepare,args):cc.update(v)
            save(r/'counterfactual_predictions_sealed.json',dict(utc=utc(),changes=cc))
            for v in ex.map(measure,args):tot.update(v)
        ok=True
    finally:save(r/'exit.json',dict(complete=ok,utc=utc(),changes=cc,actual=tot))
if __name__=='__main__':main()
