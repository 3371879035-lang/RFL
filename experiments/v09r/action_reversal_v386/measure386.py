from pathlib import Path
import os,sys
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[v]='1'
E=Path(__file__).resolve().parent;D5=E.parent/'counterexample_inquiry_v385';sys.path.insert(0,str(D5))
import numpy as np
from scipy.integrate import quad
from scipy.stats import beta
from audit385 import js,save,K,pack,eq,near,stats,delta,routes,ckcards
from effects385 import card_stats
import inquiry385_fixed as iq
from crossover386 import read_data,positive_part
from collections import defaultdict,Counter
from concurrent.futures import ProcessPoolExecutor
R=('relative','crossover','retained385');C=js(E/'contract.json')
def job(i):
    root=E/'run1';d=root/str(i);h5=D5/'run2'/str(i);lib=js(d/'frozen386.json');ad=js(d/'adopt386.json');addr=js(h5/'adopt.json');old=js(h5/'frozen385.json')['library'];counts=defaultdict(Counter);held=defaultdict(dict);phys=defaultdict(Counter);roots=set();archives=set();examples={}
    for k in K:
        t=k+'_';eq(lib[t+'retained385']==(old[t+'group'] if addr[t+'group'] else []),True)
        h,wave,pri=read_data(h5,k,109);archive=np.concatenate([h[-1]]+[v[-1] for v in wave]);archives.update(archive.tolist());born=js(d/(k+'_proposals_before_validation.json'))
        for z,e in enumerate((64,79,94)):
            fut=tuple(np.concatenate(v) for v in zip(*wave[e:e+15]));X,A,Y,M,ids=fut;p=np.concatenate(pri[e:e+15]);Z=iq.features(X)
            for ar in R[:2]:
                name=t+ar;c=counts[name+'_history'];c.update(all_tickets=len(Y))
                qq=born[ar+str(e)]
                for a,q in enumerate(qq):
                    if q is None:continue
                    s=A==a
                    if s.any():iq.report_one(q,Z[s],Y[s],M[s],p[s],ids[s],np.full(s.sum(),-1,int))
                    if iq.eligible(q):c.update(tested=1);ct=np.asarray(q['observed']).sum(1);c.update(training_abs_positive=int((ct[1]@iq.CATS)>0))
                ckcards(qq,lib[name][z])
                left,right=(born[r+str(e)] for r in R[:2])
            counts[t+'structure'].update(compared=4,different=sum((None if a is None else (a['when'],a['marker']))!=(None if b is None else (b['when'],b['marker'])) for a,b in zip(left,right)))
    for ph,n in [('trial',1),('blind',C['blind_panels'])]:
        for j in range(n):
            dd=d/f'{j:03}_{ph}';b=pack(dd/'before.npz');b2=pack(dd/'t2_issued.npz');ea=pack(dd/'early.npz');p=pack(dd/'predictions_before_outcomes.npz');z=pack(dd/'terminal.npz');tail=pack(dd/'tail.npz')['root_z_steps'];rr=routes(dd);done=js(dd/'done.json');phy=done['physical'];phys[ph].update(phy);ids=set(b['root'].tolist()+tail[:,0].tolist());assert len(ids)==phy['opened'] and not ids.intersection(roots|archives);roots.update(ids)
            assert len(rr)==phy['routes'] and sum(len(v[1]) for v in rr.values())==phy['route_steps'] and tail[:,2].sum()+phy['prefix']+phy['route_steps']==phy['steps'];used=set()
            for k in K:
                t=k+'_';at=p[t+'elig'];a0=p[t+'base3'];base=z[t+'base_z'];trip=[(l,int(e),int(u)) for l,(e,u) in enumerate(zip(ea[t+'e'],b2[t+'req2']))];paths=[]
                for l,a in enumerate(a0):
                    key=(*trip[l],int(a));used.add(key);v,path=rr[key];assert v==base[l] and path[2][0]+[path[2][1]]==b2[t+'ob2'][l].tolist() and path[2][2]==p[t+'act'][l];paths.append(path)
                xb=p[t+'features'];X=iq.features(xb);go=b['goal'][at];nom=p[t+'nom'];ok=p[t+'allow'];pri=p[t+'prior'];net={};raw={};zz0=base[at];ii=np.arange(len(at));active={}
                def route(a):
                    out=[];mm=[]
                    for l,v in zip(at,a):
                        key=(*trip[l],int(v));used.add(key);zz,tr=rr[key];assert tr[3][0]+[tr[3][1]]==p[t+'ob3'][l].tolist();out.append(zz);mm.append(iq.markers(paths[l],tr))
                    return np.array(out,int),np.array(mm,bool).reshape(-1,len(iq.MN))
                for r in R:
                    nm=t+r;ch,est,cov=iq.act(lib[nm],X,ok,pri,C['prior_mass']);eq(ch,p[nm+'_candidate']);near(est,p[nm+'_estimate']);eq(cov,p[nm+'_cover']);out,mm=route(ch);Y=delta(zz0,out,go);eq(out,z[nm+'_z']);eq(Y,z[nm+'_y']);assert done['scores'][k][r]==Y.sum()
                    net[r]=Y;raw[r]=ch;c=counts[t+ph+'_'+r];c.update(stats(Y));c.update(requests=int((ch>=0).sum()),t3=int(mm[:,0].sum()))
                if ph=='trial':
                    for r in R:eq(ad[t+r],r=='retained385' or net[r].sum()>max(0,net['retained385'].sum()))
                    continue
                yall=np.empty((len(at),4),int);ms=np.empty((len(at),4,len(iq.MN)),bool);za=yall.copy()
                for a in range(4):
                    out,m=route(np.where(nom==a,-1,a));za[:,a]=out;yall[:,a]=delta(zz0,out,go);ms[:,a]=m
                eq(za,z[t+'measured_z']);good=ok&(yall>0);c=counts[t+'possibilities'];c.update(sites=len(at),possible=int(good.any(1).sum()))
                for r in R:
                    nm=t+r;ret=r if ad[nm] else 'retained385';eq(p[nm+'_retained'],raw[ret]);eq(z[nm+'_used_y'],net[ret]);active[r]=net[ret];counts[t+'admitted_'+r].update(stats(net[ret]));vv=net[r]-net['retained385'];counts[t+'vs_current_'+r].update(stats(vv))
                    if r=='retained385':continue
                    cov=p[nm+'_cover'];est=p[nm+'_estimate'];c=counts[nm+'_scope'];c.update(has_scope=int((good&(cov>0)).any(1).sum()),expects_gain=int((good&(est>0)).any(1).sum()),chose_gain=int((net[r]>0).sum()))
                    for key,(ct,lj,ly) in card_stats(lib[nm],X,ok,pri,yall,ms).items():
                        ac=held[nm].setdefault(key,[np.zeros((2,2,3),int),0.,0.]);ac[0]+=ct;ac[1]+=lj;ac[2]+=ly
                A,B='crossover','relative';c=counts[t+'pair'];c.update(stats(net[A]-net[B]));c.update(diff=int((raw[A]!=raw[B]).sum()),after_admission=int((active[A]-active[B]).sum()))
                for lab,ss in [('gain',net[A]>net[B]),('loss',net[A]<net[B])]:
                    key=t+lab
                    if key not in examples and ss.any():
                        l=np.flatnonzero(ss)[0];examples[key]=dict(source=i,root=int(b['root'][at[l]]),goal=int(go[l]),previous_z=int(zz0[l]),relative=int(raw[B][l]),crossover=int(raw[A][l]),relative_value=int(net[B][l]),crossover_value=int(net[A][l]),all_z=za[l].tolist())
            assert used==set(rr)
    details={}
    for name,rs in held.items():
        det={};c=counts[name+'_replication']
        for key,(ct,lj,ly) in rs.items():
            h=ct.sum(1);n=h.sum(1);val=h@iq.CATS;mu=np.divide(val,n,out=np.zeros(2),where=n>0);both=bool(np.all(n>0));gap=bool(both and mu[1]>mu[0]);pos=bool(n[1] and val[1]>0)
            c.update(tested=1,had_both=int(both),relative_positive=int(gap),inner_observed=int(n[1]>0),absolute_positive=int(pos),relative_only=int(gap and not pos),pooled_inner_count=int(n[1]),pooled_inner_net=int(val[1]),joint_better=int(lj>0),y_better=int(ly>0));det[key]=dict(out_inside_counts=h.tolist(),absolute=pos,relative=gap,log_joint=float(lj),log_y=float(ly))
        details[name]=det
    return dict(source=i,unique_roots=len(roots),counts=counts,accepted=ad,physical=phys,cards=details,examples=examples)
def main():
    r=E/'run1';ex=js(r/'exit.json');assert ex['complete'];dest=r/'report';dest.mkdir()
    errs=[]
    for plus,bad,neutral in ((0,0,0),(1,5,9),(3,2,35),(10,26,59),(13,1,8)):
        n=plus+bad+neutral;a=plus+.5;b=bad+.5
        ref=(a+b)/(n+1.5)*quad(lambda u:(2*u-1)*beta.pdf(u,a,b),.5,1)[0];errs.append(abs(ref-positive_part(plus,bad,n)))
    assert max(errs)<1e-8
    su=defaultdict(Counter);pa=defaultdict(Counter);ad=Counter();nr=0
    with ProcessPoolExecutor(max_workers=4) as pool:
        for v in pool.map(job,C['sources']):
            save(dest/(str(v['source'])+'.json'),v);nr+=v['unique_roots'];ad.update(v['accepted'])
            for t,n in v['counts'].items():su[t].update(n)
            for t,n in v['physical'].items():pa[t].update(n)
    assert set(pa)==set(ex['physical']) and all(v==Counter(ex['physical'][k]) for k,v in pa.items())
    save(dest/'summary.json',dict(roots=nr,physical=pa,counts=su,adopted=ad,max_formula_numeric_error=max(errs)));print('verified',nr,flush=True)
if __name__=='__main__':main()
