"""Rebuild questions, expenditure, action, intermediate observations and terminal evidence from saved real routes. Never starts another simulator."""
import os,json,gzip,argparse,sys
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[v]='1'
from pathlib import Path
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import inquiry385_fixed as iq
from policy385_fixed import InquiryPolicy
from history385 import concat
from effects385 import card_stats,surgery
from learn384 import Model,features,CATS
E=Path(__file__).resolve().parent;D4=E.parent/'keep_challenge_v384';K=('U','T');AR=('uniform','single','group');ROLES=AR+('terminal_only','pooled','unverified')
def js(p):return json.loads(p.read_bytes())
def save(p,v):
    with p.open('x',encoding='utf8') as f:json.dump(v,f,ensure_ascii=False,indent=2)
def pack(p):
    with np.load(p) as n:return dict(n)
def eq(a,b):
    if not np.array_equal(a,b):np.testing.assert_array_equal(a,b)
def near(a,b):
    if not np.allclose(a,b,rtol=1e-10,atol=2e-10):np.testing.assert_allclose(a,b,rtol=1e-10,atol=2e-10)
def delta(old,new,g):return np.where(old&~new,-1,((new&~old)&g)!=0).astype(int)
def stats(y):return dict(n=len(y),gain=int((y>0).sum()),harm=int((y<0).sum()),net=int(y.sum()))
def routes(p):
    res={}
    with gzip.open(p/'routes.jsonl.gz','rt',encoding='utf8') as h:
        for line in h:
            l,e,u,a,z,t=json.loads(line);ky=l,e,u,a;assert ky not in res and 3<=len(t)<=14;res[ky]=(z,t)
    return res
def ckcards(got,want):
    assert len(got)==len(want)
    for a,b in zip(got,want):
        if a is None or b is None:assert a is None and b is None;continue
        for k in a:
            if k in ('log_joint','log_y'):near(a[k],b[k])
            else:assert a[k]==b[k],k
def check(arg):
    root,i,limit=arg;d=root/str(i);cfg=js(root/'start.json')['cfg'];phases=[('practice',limit)] if limit else [('practice',js(root/'train_end.json')['waves']),('trial',1),('blind',cfg['blind_panels'])]
    h4=D4/'run1'/str(i);pr4=js(h4/'frozen.json');a4=js(h4/'adopt.json')
    prior={k:Model.restore(pr4[k+'_focus']) for k in K};raw0=pack(d/'initial_history.npz');rows={};qs={};lib=defaultdict(list);rec=defaultdict(list);pay=Counter();seeds=set();counter=defaultdict(Counter);physical=defaultdict(Counter);examples={k:{} for k in K};cards_held=defaultdict(dict);acts={};ad={} if limit else js(d/'adopt.json');previous={};changes=Counter()
    for k in K:
        t=k+'_';v=tuple(raw0[t+n] for n in ('X','A','Y','M','root'));assert len(set(v[4].tolist()))==len(v[4])
        counter[t+'historical'].update(stats(v[2]))
        for ar in AR:rows[k,ar]=[v]
    for ph,nn in phases:
        if ph=='trial':
            fz=js(d/'frozen385.json');assert not seeds.intersection(set(np.r_[raw0['U_root'],raw0['T_root']].tolist()))
            for k in K:
                for ar in AR:
                    name=k+'_'+ar;li=fz['library'][name];assert len(lib[k,ar])==len(li)
                    for a,b in zip(lib[k,ar],li):ckcards(a,b)
                    ckcards(qs[k,ar],fz['latest'][name])
                for r in ROLES[:-1]:acts[k,r]=InquiryPolicy(root,i,k,r)
        for j in range(nn):
            if ph=='practice' and j%cfg['epoch']==0:
                old=js(d/f'epoch_{j:03}_before.json')
                for k in K:
                    for ar in AR:
                        key=k,ar;name=k+'_'+ar;allold=concat(rows[key]);f=iq.discover(allold);ckcards(f,old[name]);qs[key]=f;nquestion=0
                        for a,q in enumerate(f):
                            if q is None:continue
                            s=iq.inside(iq.features(allold[0]),q);ids=allold[-1];ii,oo=q['anchor'];assert np.any(s&(ids==ii)&(allold[2]==1)&(allold[1]==a)) and np.any(~s&(ids==oo)&(allold[2]==-1)&(allold[1]==a));nquestion+=1
                        counter[name+'_discovery'].update(births=nquestion)
                        if key in previous:
                            changes=sum((p is None)!=(v is None) or (p is not None and v is not None and (p['when']!=v['when'] or p['marker']!=v['marker'])) for p,v in zip(previous[key],f));counter[name+'_discovery'].update(revised=changes,comparisons=4)
                        previous[key]=f;rec[key].append([[] for _ in range(4)])
            p=d/f'{j:03}_{ph}';b=pack(p/'before.npz');er=pack(p/'early.npz');b2=pack(p/'t2_issued.npz');pre=pack(p/'predictions_before_outcomes.npz');end=pack(p/'terminal.npz');tt=pack(p/'tail.npz')['root_z_steps'];done=js(p/'done.json');rt=routes(p);pc=done['physical'];physical[ph].update(pc);this=set(b['root'].tolist()+tt[:,0].tolist());assert len(this)==pc['opened'] and not seeds.intersection(this);seeds.update(this)
            assert len(rt)==pc['routes'] and sum(len(t[1]) for t in rt.values())==pc['route_steps'] and int(tt[:,2].sum()+pc['prefix']+pc['route_steps'])==pc['steps']
            used=set()
            for k in K:
                t=k+'_';g=b['goal'];e=er[t+'e'];bobs=b2[t+'ob2'];req=b2[t+'req2'];ob=pre[t+'ob3'];live=pre[t+'live'];act2=pre[t+'act'];old3=pre[t+'v383'];eligible0=np.flatnonzero(live&~b2[t+'imm']&(old3<0));nom=ob[eligible0,9]
                raw=features(g[eligible0],bobs[eligible0],req[eligible0],ob[eligible0],act2[eligible0]);pr=prior[k].predict(raw,nom);inc=old3.copy()
                if a4[t+'focus']:inc[eligible0]=pr['choose']
                allow=(pr['pre'][:,:,2]<=pr['pre'][:,:,0])&(pr['post'][:,:,2]<=pr['post'][:,:,0])&(np.arange(4)!=nom[:,None]);ok=(inc[eligible0]<0)&allow.any(1);at=eligible0[ok];X=raw[ok];Z=iq.features(X);allow=allow[ok];mix=pr['mix'][ok];J=pr['j'][ok];ids=b['root'][at];goal=g[at];nom=nom[ok];ii=np.arange(len(at));trip=[(l,int(ee),int(u)) for l,(ee,u) in enumerate(zip(e,req))]
                eq(at,pre[t+'elig']);eq(X,pre[t+'features']);eq(allow,pre[t+'allow']);eq(inc,pre[t+'base3']);near(mix,pre[t+'prior']);near(J,pre[t+'J']);eq(nom,pre[t+'nom'])
                base=[];paths=[]
                for l,(ky,v) in enumerate(zip(trip,inc)):
                    ky=(*ky,int(v));used.add(ky);z,tr=rt[ky];base.append(z);paths.append(tr)
                    assert tr[2][0]+[tr[2][1]]==bobs[l].tolist() and tr[2][2]==act2[l] and (len(tr)>3)==live[l]
                    if live[l]:assert tr[3][0]+[tr[3][1]]==ob[l].tolist()
                base=np.array(base,int);eq(base,end[t+'base_z']);zb=base[at]
                def take(sel,aa):
                    vv=[];st=[];ms=[]
                    for l,a in zip(at[sel],aa):
                        ky=(*trip[l],int(a));used.add(ky);z,tr=rt[ky];vv.append(z);st.append(len(tr));ms.append(iq.markers(paths[l],tr))
                    return np.array(vv,int),np.array(st,int),np.array(ms,bool).reshape(-1,len(iq.MN))
                if ph=='practice':
                    budgets={}
                    for ar in AR:
                        key=k,ar;tag=t+ar+'_';sel,aa,pair,sd=[pre[tag+nm] for nm in ('sel','a','pair','side')];budget=int(pre[tag+'credit']);assert budget==pay[key]+cfg['deposit'];budgets[ar]=budget
                        parts=iq.trials(ar,qs[key],Z,X,allow,J,mix,pre['tie'][at],pre['lot'][at],budget//cfg['max_route'])
                        for va,vb in zip(parts,(sel,aa,pair,sd)):eq(va,vb)
                        assert len(np.unique(ids[sel]))==len(sel) and allow[sel,aa].all()
                        zz,ss,mm=take(sel,aa);yy=delta(zb[sel],zz,goal[sel]);eq(zz,end[tag+'actual'][:,0]);eq(ss,end[tag+'actual'][:,1]);eq(yy,end[tag+'y']);eq(mm,end[tag+'M']);eq(ids[sel],end[tag+'ids'])
                        pay[key]=int(budget-ss.sum());assert pay[key]>=0 and pay[key]==int(end[tag+'remaining']);scope=np.full(len(sel),-1,int);jlog=np.zeros(len(sel));ylog=jlog.copy()
                        for a,card in enumerate(qs[key]):
                            rr=np.flatnonzero(aa==a)
                            if card is None or not len(rr):continue
                            s=iq.inside(Z[sel[rr]],card).astype(int);m=mm[rr,card['marker']].astype(int) if card['marker']>=0 else s*0;yc=yy[rr]+1
                            p1=np.array(card['joint']);h0=np.array(card['m_y']);pp=mix[sel[rr],a,yc];ly=np.log(p1.sum(1)[s,yc]/pp);lj=np.log(p1[s,m,yc]/(pp*h0[m,yc])) if card['marker']>=0 else ly;ct=np.array(card['observed']);np.add.at(ct,(s,m,yc),1)
                            card['observed']=ct.tolist();card['log_joint']+=float(lj.sum());card['log_y']+=float(ly.sum());card['paired_sites']+=int((pair[rr]>=0).sum());scope[rr]=s;jlog[rr]=lj;ylog[rr]=ly
                            rec[key][-1][a].extend((int(si),int(mi),int(yi),float(ll),int(ri)) for si,mi,yi,ll,ri in zip(s,m,yy[rr],lj,ids[sel[rr]]))
                        eq(scope,end[tag+'scope']);near(jlog,end[tag+'log_joint']);near(ylog,end[tag+'log_y']);eq(sd[pair>=0],scope[pair>=0])
                        z0=J[sel,aa]<=1e-10;npairs=len(set(pair[pair>=0].tolist()))
                        for pid in set(pair[pair>=0].tolist()):
                            use=pair==pid;assert set(sd[use].tolist())=={0,1} and use.sum()==2 and np.unique(aa[use]).size==1
                        c=counter[t+'paid_'+ar];c.update(stats(yy));c.update(steps=int(ss.sum()),credits=cfg['deposit'],near_zero_j=int(z0.sum()),zero_j_gain=int(((yy>0)&z0).sum()),zero_j_harm=int(((yy<0)&z0).sum()),matched_pairs=npairs,changed_execution=int(mm[:,0].sum()))
                        rows[key].append((X[sel],aa,yy,mm,ids[sel]))
                    continue
                choices={};Y={};ret={};olds=js(d/'frozen385.json')['latest'] if ph=='trial' else None
                for role in ROLES:
                    tag=t+role+'_';ar=role if role in AR else 'group';mode=role if role in ('terminal_only','pooled') else 'joint'
                    if role=='unverified':c=iq.guess(qs[k,'group'],Z,allow)
                    else:
                        c,est,cov=iq.act(lib[k,ar],Z,allow,mix,cfg['prior_mass'],mode);near(est,pre[tag+'estimate']);eq(cov,pre[tag+'cover'])
                        for use in (False,True) if ph=='blind' else (False,):
                            got=acts[k,role].third(g,bobs,req,ob,act2,inc,live&~b2[t+'imm'],retained=use);want=inc.copy()
                            if not use or ad[t+role]:want[at]=c
                            eq(got,want)
                    eq(c,pre[tag+'candidate']);zz,ss,mm=take(ii,c);y=delta(zb,zz,goal);eq(y,end[tag+'y']);eq(zz,end[tag+'z']);assert y.sum()==done['scores'][k][role]
                    ch=c>=0;assert allow[ii[ch],c[ch]].all();choices[role]=c;Y[role]=y
                    counter[t+ph+'_'+role].update(stats(y));counter[t+ph+'_'+role].update(requested=int(ch.sum()),changed_execution=int(mm[:,0].sum()))
                    if ph=='trial':assert ad[t+role]==bool(y.sum()>0 and role!='unverified')
                    else:
                        ret[role]=y if ad[t+role] else y*0;eq(ret[role],end[tag+'used_y']);eq(c if ad[t+role] else np.full(len(c),-1,int),pre[tag+'retained']);counter[t+'retained_'+role].update(stats(ret[role]))
                if ph!='blind':continue
                zall=np.zeros((len(at),4),int);ms=np.zeros((len(at),4,len(iq.MN)),bool)
                for a in range(4):zall[:,a],_,ms[:,a]=take(ii,np.where(nom==a,-1,a))
                eq(zall,end[t+'measured_z']);yall=delta(zb[:,None],zall,goal[:,None]);c=counter[t+'opportunities'];c.update(sites=len(at),rescuable=int(((yall>0)&allow).any(1).sum()),harm_possible=int(((yall<0)&allow).any(1).sum()),all_solutions_nonpositive=int((((yall>0)&allow).any(1)&~((yall>0)&~allow).any(1)).sum()))
                for A,B in [('group','uniform'),('group','single'),('single','uniform'),('group','terminal_only'),('group','pooled'),('group','unverified')]:
                    conf=counter[t+'versus_'+A+'_'+B];conf.update(stats(Y[A]-Y[B]));conf.update(different=int((choices[A]!=choices[B]).sum()),retained_net=int((ret[A]-ret[B]).sum()))
                for ar in AR:
                    key=k,ar;v=card_stats(lib[key],Z,allow,mix,yall,ms)
                    for fid,(ct,lj,ly) in v.items():
                        cc=cards_held[key].setdefault(fid,[np.zeros((2,2,3),int),0.,0.]);cc[0]+=ct;cc[1]+=lj;cc[2]+=ly
                cc=surgery(k,i,lib[k,'group'],rec[k,'group'],Z,allow,mix,yall,zb,zall,goal,ids,choices['group'],examples[k],cfg['prior_mass']);counter[t+'surgery'].update(held_changed=cc,sites=len(at))
            assert used==set(rt),(len(used),len(rt))
            if ph=='practice' and (j+1)%cfg['epoch']==0:
                old=js(d/f"epoch_{j+1-cfg['epoch']:03}_after.json")
                for k in K:
                    for ar in AR:
                        key=k,ar;ckcards(qs[key],old[k+'_'+ar]);lib[key].append(qs[key])
    signed={}
    if not limit:
        for k in K:
            for ar in AR:
                key=k,ar;name=k+'_'+ar;c=counter[name+'_tests'];signed[name]={}
                for j,qq in enumerate(lib[key]):
                    for a,q in enumerate(qq):
                        if q is None:continue
                        c.update(completed_window=1)
                        if not iq.eligible(q):continue
                        fid=f'{j}:{a}';ct,lj,ly=cards_held[key][fid];train=np.asarray(q['observed']).sum(1);t0=train@CATS;h=ct.sum(1);n=h.sum(1);h0=h@CATS;covered=bool(np.all(n>0));hgap=float((h0[1]/n[1]-h0[0]/n[0])) if covered else None;trgap=float(t0[1]/train[1].sum()-t0[0]/train[0].sum())
                        base=dict(inside_outside_n=q['reg_n'][::-1],train_inside_outside_n=train.sum(1)[::-1].tolist(),train_difference=trgap,trial_log_joint=q['log_joint'],trial_log_y=q['log_y'],held_counts=h.tolist(),held_difference=hgap,held_log_joint=float(lj),held_log_y=float(ly),features=[[iq.FN[f],g,b] for f,g,b in q['when']],marker=iq.MN[q['marker']] if q['marker']>=0 else None)
                        signed[name][fid]=base;c.update(tested=1,paired_tested=int(q['paired_sites']>0),trial_joint_pos=int(q['log_joint']>0),trial_joint_neg=int(q['log_joint']<0),trial_separation_pos=int(trgap>0),held_both=int(covered),held_separation_pos=int(covered and hgap>0),trial_and_held_separation_pos=int(trgap>0 and covered and hgap>0),joint_pos_twice=int(q['log_joint']>0 and lj>0),held_joint_pos=int(lj>0),held_y_pos=int(ly>0),held_joint_only=int(lj>0 and ly<=0))
    return dict(source=i,roots=len(seeds),physical=physical,counts=counter,accepted=ad,cards=signed,examples=examples)
def main():
    pa=argparse.ArgumentParser();pa.add_argument('--run',default='run2');pa.add_argument('--prefix',type=int,default=0);pa.add_argument('--source',type=int);a=pa.parse_args();root=E/a.run;cfg=js(root/'start.json')['cfg'];pick=cfg['sources'] if a.source is None else [a.source]
    if a.prefix:
        row=check((root,pick[0],a.prefix));print('prefix',row['source'],row['roots'],flush=True);return
    rr=js(root/'exit.json');assert rr['complete'];out=root/'report';out.mkdir();total=0;cs=defaultdict(Counter);ph=defaultdict(Counter);ad=Counter()
    with ProcessPoolExecutor(max_workers=min(4,len(pick))) as ex:
        for row in ex.map(check,[(root,i,0) for i in pick]):
            save(out/(str(row['source'])+'.json'),row);total+=row['roots'];ad.update(row['accepted'])
            for k,v in row['counts'].items():cs[k].update(v)
            for k,v in row['physical'].items():ph[k].update(v)
            print('source',row['source'],'roots',row['roots'],flush=True)
    if pick==cfg['sources']:assert set(ph)==set(rr['physical']) and all(v==Counter(rr['physical'][k]) for k,v in ph.items())
    save(out/'summary.json',dict(roots=total,physical=ph,counts=cs,accepted=ad));print('verified',total,flush=True)
if __name__=='__main__':main()
