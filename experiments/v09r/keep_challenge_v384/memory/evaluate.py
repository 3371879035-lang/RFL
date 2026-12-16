"""Separate public-prefix extraction and decision sealing from grading; also checks the independent online trial."""
from path384 import *
from datetime import datetime
import argparse
def conf(p):return js(p)
def nx(a,b):np.testing.assert_allclose(a,b,rtol=1e-9,atol=1e-10)
def eq(a,b):np.testing.assert_array_equal(a,b)
def sig(base,z,g):return np.where((base&~z)!=0,-1,((~base&z&g)!=0).astype(int))
def flow(y):return dict(n=len(y),good=int((y>0).sum()),bad=int((y<0).sum()),net=int(y.sum()))
def digest(bags):
    c=Counter()
    for key,rows in bags.items():
        ids,Y=zip(*rows);Y=np.asarray(Y);n=len(Y);count=int(np.maximum(0,Y.max(1)).sum());best=int(max(0,Y.sum(0).max()))
        c.update(groups=1,rows=n,single=int(n==1),repeat_rows=n if n>1 else 0,per_task=count,common_best=best,gap=count-best,conflicting_actions=int(((Y.max(0)>0)&(Y.min(0)<0)).sum()),incompatible=int(count>best))
    return c
def check(arg):
    root,i,out,main=arg;d=(D/'run1'/str(i)) if main else root/str(i);cfg=js((D/'run1' if main else root)/'start.json')['cfg'];models=js(E/'frozen'/f'source{i}.json');bk=pack(E/'frozen'/f'prefix{i}.npz');counts=defaultdict(Counter);examples={};store={};unique=set();primary_ad=js(d/'adopt.json');ad={}
    for k in ('U','T'):
        for cond in ('current','prefix'):store[k,cond]=defaultdict(list)
    for phase,num in [('trial',1),('blind',cfg['blind_panels'])]:
        for j in range(num):
            p=d/(f'{j:03}_{phase}' if main else f'{j}_{phase}')
            parent=pack(p/'early.npz');now=pack(p/'t2_issued.npz');b=pack(p/'before.npz');q=pack(p/('predictions_before_outcomes.npz' if main else 'frozen_choices_before_finishing.npz'))
            # The extraction layer passes only timestamps 0 and 1 to the predictor, never terminal or unsubmitted alternative branches.
            need=defaultdict(list);run={}
            for k in ('U','T'):
                t=k+'_';el=q[t+'elig'];obs3=q[t+'ob3'];e=parent[t+'e'];u=now[t+('req2' if main else 'req')];X=q[t+('features' if main else 'X')]
                for j0,l in enumerate(el):need[int(l),int(e[l]),int(u[l]),-1].append((k,j0))
                run[k]=dict(el=el,X=X,goal=b['goal'][el],nom=obs3[el,9],H=np.empty((len(el),22),int),ids=b['root'][el],trip=[(int(l),int(e[l]),int(u[l])) for l in el])
            with gzip.open(p/'routes.jsonl.gz','rt',encoding='utf8') as f:
                for ln in f:
                    l,e,u,v,_,tr=json.loads(ln);key=l,e,u,v
                    if key in need:
                        for k,j0 in need.pop(key):run[k]['H'][j0]=prefix(tr)
            assert not need
            intents={}
            for k,a in run.items():
                t=k+'_';X=a['X'];H=a['H'];gg=a['goal'];nom=a['nom'];bank=tuple(bk[t+nm] for nm in ('prefix','goal','root'));rg=np.random.default_rng(3849317+83*i+17*j+73*(phase=='blind'))
                if main:S=selection(bank,X[:,0].astype(int),rg)
                else:
                    eq(H,q[t+'H']);S=q[t+'S'];allowed={gr:set(hh.tobytes() for hh in bank[0][bank[1]==gr]) for gr in (0,1)}
                    assert all(v.tobytes() in allowed[int(g)] for v,g in zip(S,X[:,0]))
                preds,weight=Forecast(models[k]).predict(X,H,S);ac={r:winner(v@CATS,nom) for r,v in preds.items()};a.update(preds=preds,ac=ac)
                for r,aa in ac.items():
                    intents[t+r]=aa
                    if not main:eq(aa,q[t+r+'_action']);nx(preds[r],q[t+r+'_p'])
            selector=out/f'choices_{i}_{phase}_{j}.npz'
            with selector.open('xb') as f:np.savez_compressed(f,**intents)
            # Only after that file is sealed: native outcomes and full routes enter grading.
            z=pack(p/'terminal.npz');rt={}
            with gzip.open(p/'routes.jsonl.gz','rt',encoding='utf8') as f:
                for ln in f:
                    l,e,u,v,zz,tr=json.loads(ln);rt[l,e,u,v]=zz,tuple(row[2] for row in tr)
            rr=set(b['root'].tolist())
            if not main:tail=pack(p/'tail.npz')['rows'];rr|=set(tail[:,0].tolist());phys=js(p/'done.json')['physical'];assert len(rr)==phys['opened'] and len(rt)==phys['routes'] and sum(len(vv[1]) for vv in rt.values())==phys['route_steps'] and phys['steps']==phys['route_steps']+phys['prefix']+tail[:,2].sum()
            else:rr|=set(pack(p/'tail.npz')['root_z_steps'][:,0].tolist())
            assert not unique&rr;unique.update(rr)
            for k,a in run.items():
                t=k+'_';el=a['el'];X=a['X'];H=a['H'];nom=a['nom'];g=a['goal'];trip=a['trip'];n=len(el);ii=np.arange(n);ids=a['ids'];base=np.asarray([rt[(*ky,-1)][0] for ky in trip]);incpath=[rt[(*ky,-1)][1] for ky in trip]
                eq(base,z[t+('base_z' if main else 'zbase')][el])
                # Main native admission did not exhaust branches, so no shadow grades or adoption claims on its trial cohort.
                if main and phase=='trial':continue
                if phase=='blind':
                    allz=np.asarray([[rt[(*ky,aa if aa!=no else -1)][0] for aa in range(4)] for ky,no in zip(trip,nom)]).reshape(-1,4);eq(allz,z[t+('measured_z' if main else 'all_z')]);Y=sig(base[:,None],allz,g[:,None])
                    for ii0 in ii:
                        store[k,'current'][X[ii0].tobytes()].append((int(ids[ii0]),Y[ii0]))
                        store[k,'prefix'][(X[ii0].tobytes(),H[ii0].tobytes())].append((int(ids[ii0]),Y[ii0]))
                vrole={}
                for role,aa in a['ac'].items():
                    seq=[rt[(*ky,int(v))][1] for ky,v in zip(trip,aa)];zz=np.array([rt[(*ky,int(v))][0] for ky,v in zip(trip,aa)]);val=sig(base,zz,g);vrole[role]=val
                    c=counts[t+phase+'_'+role];c.update(flow(val));c.update(submits=int((aa>=0).sum()),actual_path_changes=sum(x!=h for x,h in zip(seq,incpath)))
                    if not main:
                        eq(zz,z[t+role+'_z']);eq(val,z[t+role+'_y'])
                        if phase=='trial':ad[t+role]=bool(val.sum()>0);assert ad[t+role]==primary_ad[t+role]
                        else:
                            kept=val if ad[t+role] else val*0;eq(kept,z[t+role+'_retained']);counts[t+'retained_'+role].update(flow(kept))
                    if phase=='blind':
                        ok=np.arange(4)!=nom[:,None];y=Y[ok]+1;pred=a['preds'][role][ok];cx=counts[t+'predict_'+role];cx.update(n=len(y),log=float(-np.log(pred[np.arange(len(y)),y]).sum()),brier=float(((pred-np.eye(3)[y])**2).sum()))
                if phase=='blind':
                    for left,right in [('mix','current'),('mix','placebo'),('past','current'),('mix','past')]:
                        diff=vrole[left]-vrole[right];c=counts[t+'versus_'+left+'_'+right];c.update(flow(diff));c.update(choice_changes=int((a['ac'][left]!=a['ac'][right]).sum()))
                        for name,sel in [('better',diff>0),('worse',diff<0)]:
                            jj=np.flatnonzero(sel);tag=t+left+'_'+right+'_'+name
                            if len(jj) and tag not in examples:
                                h=int(jj[0]);examples[tag]=dict(root=int(ids[h]),goal=int(g[h]),base=int(base[h]),left=int(a['ac'][left][h]),right=int(a['ac'][right][h]),left_y=int(vrole[left][h]),right_y=int(vrole[right][h]),earlier=H[h].tolist(),all_z=allz[h].tolist())
    for (k,cond),bags in store.items():
        counts[k+'_bound_'+cond]=digest(bags)
        for rows in bags.values():
            ids,Y=zip(*rows);Y=np.array(Y)
            ac=np.flatnonzero((Y.max(0)>0)&(Y.min(0)<0))
            if len(ac) and k+'_'+cond+'_opposite' not in examples:
                a=int(ac[0]);examples[k+'_'+cond+'_opposite']=dict(source=i,action=a,helps=ids[int(np.argmax(Y[:,a]))],hurts=ids[int(np.argmin(Y[:,a]))],all_y=Y.tolist())
    return dict(source=i,case_roots=len(unique),counts=counts,accepted=ad,examples=examples)
def main():
    p=argparse.ArgumentParser();p.add_argument('--run',default='live1');p.add_argument('--main',action='store_true');p.add_argument('--out');a=p.parse_args();root=D/'run1' if a.main else E/a.run
    assert js(root/'exit.json')['complete']
    if a.run!='livewire' or a.main:
        froze=datetime.fromisoformat(js(E/'frozen'/'done.json')['utc']);stamp=datetime.fromisoformat(js(root/('train_end.json' if a.main else 'start.json'))['utc']);assert froze<stamp
    out=E/(a.out or ('v384_held' if a.main else a.run+'_report'));out.mkdir();inds=js(root/'start.json')['cfg']['sources'];C=defaultdict(Counter);ad=Counter();n=0
    with ProcessPoolExecutor(max_workers=min(4,len(inds))) as pool:
        for rr in pool.map(check,[(root,i,out,a.main) for i in inds]):
            write(out/(str(rr['source'])+'.json'),rr);n+=rr['case_roots'];ad.update(rr['accepted'])
            for k,v in rr['counts'].items():C[k].update(v)
    write(out/'summary.json',dict(roots_checked=n,counts=C,accepted=ad));print('Verified earlier public histories and independently stored choices:',n)
if __name__=='__main__':main()
