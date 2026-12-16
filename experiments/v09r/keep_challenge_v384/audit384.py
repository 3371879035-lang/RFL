"""Reconstruct paid evidence, terminal effects, complete issued routes, admissions and deployed answers from stored files, without replaying the environment."""
from pathlib import Path
import os,sys,json,gzip,argparse
for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[v]='1'
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from collections import Counter,defaultdict
from scipy.special import expit
from learn384 import Model,Cases,features,allocate,propose,CATS,bins,prob,winner,P,NAMES
from policy384 import Reconsider
E=Path(__file__).resolve().parent;D3=E.parent/'receipt_timing_v383'
from learn383 import value
R=('history','uniform','focus','focus_pre','focus_post');AR=('uniform','focus')
js=lambda p:json.loads(p.read_bytes())
def pack(p):
    with np.load(p) as f:return dict(f)
def eq(x,y):np.testing.assert_array_equal(x,y)
def nx(x,y):np.testing.assert_allclose(x,y,rtol=1e-9,atol=1e-10)
def dump(p,v):
    with p.open('x',encoding='utf8') as f:json.dump(v,f,ensure_ascii=False,indent=2)
def tick(y):return dict(n=len(y),g=int((y>0).sum()),b=int((y<0).sum()),net=int(y.sum()))
def routes(p):
    with gzip.open(p/'routes.jsonl.gz','rt',encoding='utf8') as f:
        out={}
        for line in f:
            l,e,u,v,z,tr=json.loads(line);key=l,e,u,v;assert key not in out and 3<=len(tr)<=14;out[key]=(z,tr)
        return out
def splitnodes(m):return set((a,i,tuple(path),t['feature'],round(float(t['cut']),7)) for a,c in enumerate(m.f) for i,tree in enumerate(c['trees']) for t,path in walk(tree.nodes))
def walk(nd,i=0,pre=()):
    t=nd[i]
    if 'feature' not in t:return
    yield t,pre
    key=(t['feature'],round(float(t['cut']),7))
    yield from walk(nd,t['left'],pre+((key,0),));yield from walk(nd,t['right'],pre+((key,1),))
def independent_counts(model,X,A,Y,fold):
    for a,row in enumerate(model.f):
        obs=(A==a)&(fold>=2)&(fold<4);wit=(A==a)&(fold==4);ii=[]
        for tr,v,c in zip(row['trees'],(X[:,:P],X),row['counts']):
            leaves=bins(tr,v);idx=leaves[obs];calc=np.bincount(3*idx+Y[obs]+1,minlength=3*len(c)).reshape(-1,3)+.5;eq(c,calc);ii.append(leaves)
        l,j=ii[0][wit],ii[1][wit];lab=Y[wit]+1
        p,q=[c/c.sum(1)[:,None] for c in row['counts']];term=np.log(q[j,lab])-np.log(p[l,lab]);score=np.bincount(j,weights=term,minlength=len(q));nx(score,row['logodds'])
def witness_table(model,new):
    X,A,Y,F,roots,Z0,Z1=new;out=[]
    for a,m in enumerate(model.f):
        s=np.flatnonzero((A==a)&(F==4));j=bins(m['trees'][1],X[s]);i=bins(m['trees'][0],X[s,:P]);p,q=[prob(c) for c in m['counts']];dy=Y[s]+1;log=np.log(q[j,dy]/p[i,dy]);total=np.bincount(j,weights=log,minlength=len(q));lo=np.zeros(len(q));hi=lo.copy();li=np.full(len(q),-1,int);ri=li.copy()
        for t,leaf in enumerate(j):
            v=log[t]
            if v<lo[leaf]:lo[leaf]=v;li[leaf]=s[t]
            if v>hi[leaf]:hi[leaf]=v;ri[leaf]=s[t]
        out.append((total,lo,hi,li,ri))
    return out
def check(arg):
    root,i=arg;d=root/str(i);cfg=js(root/'start.json')['cfg'];fin=js(root/'train_end.json');nw=fin['waves'];ad=js(d/'adopt.json');olds=js(d/'initial_models.json');fs=js(d/'frozen.json');archive=pack(d/'initial_evidence.npz')
    models={};case={};count=defaultdict(Counter);phys=defaultdict(Counter);packs={};examples={};wit={};roll=Counter();data=defaultdict(list);roots=set();sn={}
    for k in ('U','T'):
        models[k,'history']=Model.restore(olds[k])
        for a in AR:models[k,a]=Model.restore(fs[k+'_'+a])
        for c in fin.get('checkpoints',{}):
            s=js(d/f'practice_at_{c}s.json')
            for r in AR:sn[k,r,c]=Model.restore(s[k+'_'+r])
    def evidence():
        for k in ('U','T'):
            t=k+'_';old=tuple(archive[t+b] for b in ('x','a','y','fold'));oids=archive[t+'root'];assert len(set(zip(oids.tolist(),old[1].tolist())))==len(oids)
            order=np.argsort(oids);rr=oids[order];eq(np.diff(old[3][order])[np.diff(rr)==0],0)
            base=Model().fit(Cases(old),True);assert base.pack()==olds[k]
            for r in AR:
                key=k,r;new=tuple(np.concatenate(v) for v in zip(*data[key]));m=models[key];full=[np.concatenate((a,b)) for a,b in zip(old,new[:4])];independent_counts(m,*full)
                # Exact final split topology (last scheduled regrowth only); all later paid labels already checked in the fitted counts.
                cut=nw//cfg['refind']*cfg['refind'];hist=Cases(old)
                for v in data[key][:cut]:hist.add(*v[:4])
                built=Model().fit(hist,True);assert [v['trees'] for v in built.pack()]==[v['trees'] for v in m.pack()]
                w=witness_table(m,new);wit[key]=(w,new);oldnd=splitnodes(base);newnd=splitnodes(m);ss=count[t+'learning_'+r]
                ss.update(learnt_splits=len(newnd),new_splits=len(newnd-oldnd),lost_old_splits=len(oldnd-newnd),fresh_witnesses=int((new[3]==4).sum()),fit_rows=len(full[1]),genuine_initial_roots=len(np.unique(oids)),initial_pairs=len(oids))
    for ph,L in [('practice',nw),('trial',1),('blind',cfg['blind_panels'])]:
        if ph=='trial':evidence()
        for j in range(L):
            p=d/f'{j:03}_{ph}';b=pack(p/'before.npz');b2=pack(p/'t2_issued.npz');er=pack(p/'early.npz');q=pack(p/'predictions_before_outcomes.npz');z=pack(p/'terminal.npz');tail=pack(p/'tail.npz')['root_z_steps'];pc=js(p/'done.json');rt=routes(p);phys[ph].update(pc['physical'])
            m=pc['physical'];newro=set(b['root'].tolist()+tail[:,0].tolist());assert not roots&newro and len(newro)==m['opened'];roots.update(newro);assert len(rt)==m['routes'] and sum(len(h[1]) for h in rt.values())==m['route_steps'] and m['steps']==m['route_steps']+tail[:,2].sum()+m['prefix']
            used=set()
            for k in ('U','T'):
                t=k+'_';g=b['goal'];obs=b2[t+'ob2'];req=b2[t+'req2'];e=er[t+'e'];live=q[t+'live'];ob3=q[t+'ob3'];act=q[t+'act'];inc=q[t+'base3'];elig=q[t+'elig'];ne=len(elig);gg=g[elig];nom=ob3[elig,9];X=q[t+'features'];ir=np.arange(ne);trip=[(l,int(e[l]),int(req[l])) for l in range(len(g))]
                eq(elig,np.flatnonzero(live&~b2[t+'imm']&(inc<0)));eq(X,features(gg,obs[elig],req[elig],ob3[elig],act[elig]));base=[];basepath=[]
                for l,(ky,v) in enumerate(zip(trip,inc)):
                    full=(*ky,int(v));used.add(full);zz,tr=rt[full];base.append(zz);basepath.append([w[2] for w in tr]);eq(tr[2][0]+[tr[2][1]],obs[l]);assert tr[2][2]==act[l] and live[l]==(len(tr)>3)
                    if live[l]:eq(tr[3][0]+[tr[3][1]],ob3[l])
                eq(base,z[t+'base_z']);zb=np.asarray(base)[elig];rawids=b['root'][elig]
                def route_take(ls,a):
                    res=[];steps=[];seq=[]
                    for ix,ac in zip(ls,a):
                        l=elig[ix];ky=(*trip[l],int(ac));used.add(ky);zz,tr=rt[ky];res.append(zz);steps.append(len(tr));seq.append([w[2] for w in tr])
                    return np.asarray(res,int),np.asarray(steps,int),seq
                if ph=='practice':
                    for ar in AR:
                        f=t+ar+'_';s=q[f+'sel'];a=q[f+'alt'];J=q[f+'J'];key=k,ar;budget=int(q[f+'credit'])
                        assert budget==roll[key]+cfg['deposit'];eq(s,allocate(J,q['lot'][elig],min(ne,budget//14),ar=='focus'));assert (a!=nom).all();zz,steps,seq=route_take(s,a[s]);y=value(zb[s],zz,gg[s]);eq(zz,z[f+'actual'][:,0]);eq(steps,z[f+'actual'][:,1]);eq(y,z[f+'y'])
                        roll[key]=budget-int(steps.sum());assert roll[key]>=0 and roll[key]==int(z[f+'remaining']);data[key].append((X[s],a[s],y,q['fold'][elig[s]],rawids[s],zb[s],zz))
                        c=count[t+'practice_'+ar];c.update(tick(y));prior=q[f+'p'][s];idx=np.arange(len(s));c.update(spent=int(steps.sum()),deposited=cfg['deposit'],initially_keep=int((q[f+'candidate'][s]<0).sum()),nonbehavioral=int((a[s]!=q[f+'candidate'][s]).sum()),positive_J=int((J[s]>1e-10).sum()),J_sum=float(J[s].sum()),preq_log=float(np.log(prior[idx,y+1]).sum()),changed_path=sum(v!=basepath[elig[h]] for v,h in zip(seq,s)),changed_t3=sum(v[3]!=basepath[elig[h]][3] for v,h in zip(seq,s)))
                    continue
                Y={};op={};ret={}
                for role in R:
                    ar=role.split('_')[0];md=models[k,ar];pr=md.predict(X,nom);ac=pr[{'focus_pre':'pre_choice','focus_post':'post_choice'}.get(role,'choose')];op[role]=ac
                    eq(ac,q[t+role+'_candidate']);zz,_,seq=route_take(ir,ac);y=value(zb,zz,gg);Y[role]=y;eq(y,z[t+role+'_y']);eq(zz,z[t+role+'_z']);assert int(y.sum())==pc['scores'][k][role]
                    c=count[t+ph+'_'+role];c.update(tick(y));c.update(changed_request=int((ac>=0).sum()),changed_path=sum(v!=basepath[l] for v,l in zip(seq,elig)),changed_t3=sum(v[3]!=basepath[l][3] for v,l in zip(seq,elig)))
                    if ph=='trial':assert ad[t+role]==bool(y.sum()>0);continue
                    ret[role]=y if ad[t+role] else y*0;eq(ret[role],z[t+role+'_used_y']);count[t+'retained_'+role].update(tick(ret[role]))
                    for raw in (True,False):
                        aid=(k,role,raw)
                        if aid not in packs:packs[aid]=Reconsider(root,i,k,role,candidate=raw)
                        actor=packs[aid];dec=actor.decide(b2[t+'x'],g,obs,b2[t+'base']);eq(dec['req2'],req);sel=dec['pending'];late=actor.after(dec,ob3[sel],act[sel],live[sel]);allop=np.full(len(g),-1,int);allop[sel]=late;want=inc.copy()
                        if raw or ad[t+role]:want[elig]=ac
                        eq(allop,want)
                if ph!='blind':continue
                allz=np.column_stack([route_take(ir,np.where(nom==a,-1,a))[0] for a in range(4)]);eq(allz,z[t+'measured_z']);ally=value(zb[:,None],allz,gg[:,None]);ours=lambda a:np.where(a>=0,ally[ir,a.clip(0)],0)
                has=(ally>0).any(1);hurt=(ally<0).any(1);c=count[t+'menu'];c.update(n=ne,baseline_met=int(((zb&gg)!=0).sum()),rescuable=int(has.sum()),harm_possible=int(hurt.sum()),both=int((has&hurt).sum()))
                for role in R:
                    count[t+'menu_'+role].update(rescued=int((Y[role]>0).sum()),kept_despite_rescue=int((has&(op[role]<0)).sum()),wrong_change_despite_rescue=int((has&(op[role]>=0)&(Y[role]<=0)).sum()))
                for A,B in [('focus','uniform'),('focus','history'),('uniform','history'),('focus','focus_pre'),('focus','focus_post')]:
                    c=count[t+'diff_'+A+'_'+B];c.update(tick(Y[A]-Y[B]));c.update(changed_request=int((op[A]!=op[B]).sum()),retained_net=int((ret[A]-ret[B]).sum()))
                for (kk,r,s),md in sn.items():
                    if kk==k:count[t+'time_'+r+'_'+str(s)].update(tick(ours(md.predict(X,nom)['choose'])))
                for r in AR:
                    md=models[k,r];pr=md.predict(X,nom)
                    for nm in ('mix','pre','post','weight','j'):nx(pr[nm],q[t+r+'_'+nm])
                    W,new=wit[k,r];raw=pr['choose'];vi=pr['mix']@CATS;dp=pr['pre']@CATS;dq=pr['post']@CATS;no=vi.copy();sensitive=np.zeros(ne,bool)
                    for a in range(4):
                        total,low,high,idxlo,idxhi=W[a];lf=pr['leaf'][:,a,1];lod=md.f[a]['logodds'][lf];ww=expit(lod-total[lf]);no[:,a]=(1-ww)*dp[:,a]+ww*dq[:,a]
                        for terms,idx in [(low,idxlo),(high,idxhi)]:
                            w1=expit(lod-terms[lf]);vm=vi.copy();vm[:,a]=(1-w1)*dp[:,a]+w1*dq[:,a];counter=winner(vm,nom);fl=(raw!=counter)&(idx[lf]>=0);sensitive|=fl
                            for dire,ok in [('improves',ours(raw)>ours(counter)),('harms',ours(raw)<ours(counter))]:
                                exkey=t+r+'_witness_'+dire
                                jj=np.flatnonzero(fl&ok)
                                if len(jj) and exkey not in examples:
                                    l=int(jj[0]);v=int(idx[lf[l]]);examples[exkey]=dict(source=i,held_root=int(rawids[l]),training_root=int(new[4][v]),trained_action=int(a),train_base_z=int(new[5][v]),train_alternative_z=int(new[6][v]),train_y=int(new[2][v]),term=float(terms[lf[l]]),trust_without=float(w1[l]),trust_with=float(pr['weight'][l,a]),held_without=int(counter[l]),held_with=int(raw[l]),held_baseline_z=int(zb[l]),held_without_z=int(zb[l] if counter[l]<0 else allz[l,counter[l]]),held_with_z=int(zb[l] if raw[l]<0 else allz[l,raw[l]]),goal=int(gg[l]),held_pre=pr['pre'][l,a].tolist(),held_post=pr['post'][l,a].tolist())
                    alt=winner(no,nom);c=count[t+'fresh_witness_'+r];c.update(tick(ours(raw)-ours(alt)));c.update(action_shift=int((raw!=alt).sum()),single_sensitive=int(sensitive.sum()))
                    lab=ally+1;av=np.arange(4)!=nom[:,None];label=lab[av];k0=np.arange(len(label))
                    for ac in ('pre','post','mix'):
                        prb=pr[ac][av];c=count[t+'risk_'+r+'_'+ac];c.update(n=len(label),logsum=float(-np.log(prb[k0,label]).sum()),briersum=float(((prb-np.eye(3)[label])**2).sum()))
            assert used==set(rt)
    return dict(source=i,verified_roots=len(roots),counts=count,accepted=ad,physical=phys,examples=examples)
def main():
    p=argparse.ArgumentParser();p.add_argument('--root',default='run1');p.add_argument('--report',default='report');a=p.parse_args();root=E/a.root;cfg=js(root/'start.json')['cfg'];rr=js(root/'exit.json');assert rr['complete'];out=root/a.report;out.mkdir();cc=defaultdict(Counter);ad=Counter();pp=defaultdict(Counter);n=0
    with ProcessPoolExecutor(max_workers=min(5,len(cfg['sources']))) as pool:
        for row in pool.map(check,[(root,i) for i in cfg['sources']]):
            dump(out/(str(row['source'])+'.json'),row);n+=row['verified_roots'];ad.update(row['accepted'])
            for k,v in row['counts'].items():cc[k].update(v)
            for k,v in row['physical'].items():pp[k].update(v)
    assert set(pp)==set(rr['physical']) and all(v==Counter(rr['physical'][k]) for k,v in pp.items())
    dump(out/'summary.json',dict(verified_roots=n,counts=cc,accepted=ad,physical=pp));print('Verified complete rows, requested and executed actions, budgets and chronological partitions:',n)
if __name__=='__main__':main()
