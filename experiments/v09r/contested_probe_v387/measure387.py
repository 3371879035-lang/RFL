"""Real-route read-back of live inquiries, chronological online learning and independent ordinary tasks. Does not run the simulator."""
import os,json,sys,argparse
for _k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[_k]='1'
from pathlib import Path
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.linalg import solve
from policy387 import E,D5,D6,PublicPolicy,start_values
from learner387 import Learner,select,take,cat,pick,PAIRS
from audit385 import js,save,pack,eq,near,stats,delta,routes,iq
from crossover386 import read_data
from learn384 import Model,features,CATS
K=('U','T');AR=('uniform','hard','inquire');ROLES=AR+('direct','mediated','fixed_mix','before_practice','relative386','narrow386','current')
def restore(m):
    a=Learner.restore({s:np.copy(v) for s,v in m.pack().items()});a.hist=m.hist;a.cfg=m.cfg;a.dim=m.dim;a.rows=m.rows.copy();a.fresh=m.fresh;return a
def nset(ix,aa,root):return set((int(root[i]),int(a),int(b)) for i,(a,b) in zip(ix,aa))
def narrow_fit(m):
    X,A,Y,M,ids,sur,B=cat(m.rows);w=[]
    for a in range(4):
        sel=A==a;F=m.enc(X[sel],a,.25);w.append(solve(m.cfg['lam']*np.eye(m.dim)+F.T@F,F.T@(Y[sel]-B[sel,1]),assume_a='pos',check_finite=False))
    return w
def expect(z,aa):return np.where(aa<0,0,z[np.arange(len(aa)),aa.clip(0)])
def acc(c,d,y):
    c.update(n=len(d),mse_sum=float(((d-y)**2).sum()),mae_sum=float(np.abs(d-y).sum()),inform=int((y!=0).sum()),right_sign=int(((y!=0)&(np.sign(d)==np.sign(y))).sum()))
def check(arg):
    r,i=arg;cfg=js(r/'start.json')['cfg'];d=r/str(i);fin=js(r/'train_end.json');nw=fin['waves'];ad=js(d/'adopt.json');old6=js(D6/'run1'/str(i)/'frozen386.json');old4=js(iq.D4/'run1'/str(i)/'frozen.json');ad4=js(iq.D4/'run1'/str(i)/'adopt.json')
    models={};prior={};lib={};stale={};roll=Counter();s=defaultdict(Counter);phys=defaultdict(Counter);usedroots=set();archive=set();deleted={};ex={};removed={};narrow={};actors={};snaps={};panel={};hist=pack(d/'initial_memory.npz')
    for k in K:
        t=k+'_';h=tuple(hist[t+u] for u in ('X','A','Y','M','root','res'));archive.update(h[4].tolist())
        _,oldhist,oldp=read_data(D5/'run2'/str(i),k,109);pr=cat(oldhist)
        for a,b in zip(pr,h[:5]):eq(a,b)
        near(h[5],h[2]-np.concatenate(oldp)@CATS);assert len(np.unique(h[4]))==len(h[4])
        lib[k]={role:old6[t+role] for role in ('relative','crossover','retained385')};prior[k]=Model.restore(old4[t+'focus'])
        for ar in AR:models[k,ar]=Learner(h,cfg)
    def seal(key):
        f=pack(d/(key+'387.npz'))
        for (k,ar),m in models.items():
            for nm,v in m.pack().items():near(f[k+'_'+ar+'_'+nm],v)
    seal('initial')
    for ph,L in [('practice',nw),('trial',1),('blind',cfg['blind_panels'])]:
        if ph=='trial':
            seal('frozen')
            for k in K:
                narrow[k]=narrow_fit(models[k,'inquire'])
                for rr in ROLES:actors[k,rr]=PublicPolicy(r,i,k,rr)
                for stamp in fin['checkpoints']:
                    store=pack(d/f'practice_at_{stamp}s_387.npz')
                    for ar in AR:snaps[k,ar,stamp]=Learner.restore({s0:store[k+'_'+ar+'_'+s0] for s0 in Learner.fields})
        for j in range(L):
            p=d/f'{j:03}_{ph}';b=pack(p/'before.npz');b2=pack(p/'t2_issued.npz');early=pack(p/'early.npz');pre=pack(p/'predictions_before_outcomes.npz');after=pack(p/'terminal.npz');tail=pack(p/'tail.npz')['root_z_steps'];done=js(p/'done.json');rt=routes(p);physical=done['physical'];phys[ph].update(physical);sroot=set(b['root'].tolist()+tail[:,0].tolist())
            assert not sroot.intersection(usedroots) and not sroot.intersection(archive) and len(sroot)==physical['opened'];usedroots.update(sroot);assert len(rt)==physical['routes'] and sum(len(v[1]) for v in rt.values())==physical['route_steps'] and physical['steps']==physical['route_steps']+physical['prefix']+int(tail[:,2].sum());opened=set()
            for k in K:
                t=k+'_';go=b['goal'];bobs=b2[t+'ob2'];req=b2[t+'req2'];ob=pre[t+'ob3'];e2=pre[t+'act'];live=pre[t+'live'];imm=b2[t+'imm'];o3=pre[t+'v383'];inc=o3.copy();eligible=np.flatnonzero(live&~imm&(o3<0));nom=ob[eligible,9];xx=features(go[eligible],bobs[eligible],req[eligible],ob[eligible],e2[eligible]);p4=prior[k].predict(xx,nom);inc[eligible]=p4['choose'] if ad4[t+'focus'] else -1
                al=(p4['pre'][:,:,2]<=p4['pre'][:,:,0])&(p4['post'][:,:,2]<=p4['post'][:,:,0])&(np.arange(4)!=nom[:,None]);use=(inc[eligible]<0)&al.any(1);at=eligible[use];allow=al[use];X=xx[use];mix=p4['mix'][use];nom=nom[use];ids=b['root'][at];ix=np.arange(len(at));gg=go[at];eq(inc,pre[t+'base3']);eq(at,pre[t+'elig']);eq(allow,pre[t+'allow']);eq(X,pre[t+'features']);near(mix,pre[t+'prior'])
                base,ops=start_values(lib[k],X,allow,mix,cfg['prior_mass']);oldkeep=(ops['relative']<0)&(ops['crossover']<0);near(base,pre[t+'base_heads'])
                for r0,c0 in ops.items():eq(c0,pre[t+'old_'+r0])
                trip=[(l,int(e),int(u)) for l,(e,u) in enumerate(zip(early[t+'e'],req))];paths=[];bz=[]
                for l,v in enumerate(inc):
                    ky=(*trip[l],int(v));opened.add(ky);z,tr=rt[ky];bz.append(z);paths.append(tr)
                    assert tr[2][0]+[tr[2][1]]==bobs[l].tolist() and tr[2][2]==int(e2[l]) and live[l]==(len(tr)>3)
                    if live[l]:assert tr[3][0]+[tr[3][1]]==ob[l].tolist()
                bz=np.asarray(bz,int);eq(bz,after[t+'base_z']);zb=bz[at]
                def run_take(sel,actions,charge=False):
                    zz=[];steps=[];mm=[]
                    for l,a in zip(at[sel],actions):
                        ky=(*trip[l],int(a));opened.add(ky);v,tr=rt[ky];assert tr[:3]==paths[l][:3] and tr[3][:2]==paths[l][3][:2]
                        zz.append(v);steps.append(len(tr) if (not charge or a>=0) else 0);mm.append(iq.markers(paths[l],tr))
                    return np.array(zz,int),np.array(steps,int),np.asarray(mm,bool).reshape(-1,len(iq.MN))
                lot=pre['lot'][at];ties=pre['pair_ties'][at];draw=pre['draw'][at];pred={}
                for ar in AR:
                    key=k,ar;tag=t+ar+'_';m=models[key];pr=m.predict(X,base,allow,draw if ph=='practice' else None);pred[ar]=pr
                    for nm in ('mu','sd','gate','choice','votes','pm','state'):near(pr[nm],pre[tag+nm])
                    eq(m.marker,pre[tag+'marker'])
                    if ph!='practice':continue
                    probs=pr['probs'];near(probs,pre[tag+'probs']);budget=int(pre[tag+'credit']);assert budget==roll[key]+cfg['deposit'];sel,aa,why,priorities=select(ar,allow,pr['votes'],probs,lot,ties,budget//cfg['max_route'])
                    for nm,v in zip(('sel','aa','reason','priority'),(sel,aa,why,priorities)):near(v,pre[tag+nm])
                    assert len(np.unique(sel))==len(sel) and (aa[:,0]<aa[:,1]).all()
                    Y=np.empty(aa.shape,int);ZZ=Y.copy();cost=Y.copy();MM=np.zeros((*aa.shape,len(iq.MN)),bool)
                    for side in (0,1):
                        ac=aa[:,side];non=ac>=0;assert allow[sel[non],ac[non]].all();v,cs,mm=run_take(sel,ac,True);Y[:,side]=delta(zb[sel],v,gg[sel]);ZZ[:,side]=v;cost[:,side]=cs;MM[:,side]=mm
                    eq(ZZ,after[tag+'z']);eq(Y,after[tag+'y']);eq(MM,after[tag+'M']);eq(cost,after[tag+'steps']);eq(ids[sel],after[tag+'root']);roll[key]=budget-int(cost.sum());assert roll[key]>=0 and roll[key]==int(after[tag+'remaining'])
                    observed=Y[:,0]-Y[:,1];choices=pr['votes'][sel];current_keep=(choices<0).all(1);hard_diff=choices[:,0]!=choices[:,1]
                    pd=np.stack([take(pr['mu'][:,h],sel,aa[:,0])-take(pr['mu'][:,h],sel,aa[:,1]) for h in range(2)],1);near(pd,after[tag+'pre_delta']);eq(observed,after[tag+'observed_delta'])
                    for subset,ss in [('all',np.ones(len(sel),bool)),('uniform',why==0),('targeted',(why==1)|(why==2)),('fallback',why==3),('target_both_keep',((why==1)|(why==2))&current_keep),('old_both_keep',oldkeep[sel])]:
                        c=s[t+'queries_'+ar+'_'+subset];a0=aa[ss];y0=Y[ss];c.update(n=int(ss.sum()),paid=int((a0>=0).sum()),steps=int(cost[ss].sum()),two_nonkeep=int((a0>=0).all(1).sum()),inform=int((observed[ss]!=0).sum()),gain=int(((y0>0)&(a0>=0)).sum()),harm=int(((y0<0)&(a0>=0)).sum()),roots_gain=int((y0>0).any(1).sum()),roots_harm=int((y0<0).any(1).sum()),old_keep=int(oldkeep[sel[ss]].sum()),current_keep=int(current_keep[ss].sum()),current_disagree=int(hard_diff[ss].sum()),signed=int(y0.sum()))
                    gate=pr['gate'][sel];hy=(1-gate)*pd[:,0]+gate*pd[:,1];acc(s[t+'pred_paid_'+ar+'_blended'],hy,observed)
                    for h in range(2):acc(s[t+'pred_paid_'+ar+'_'+str(h)],pd[:,h],observed)
                    if ar=='inquire':
                        # Is next real practice changed by the previous wave of physical feedback?
                        actual=nset(sel[why==2],aa[why==2],ids)
                        if k in stale:
                            beforepr=stale[k].predict(X,base,allow,draw);oi,oa,ow,_=select(ar,allow,beforepr['votes'],beforepr['probs'],lot,ties,budget//cfg['max_route']);other=nset(oi[ow==2],oa[ow==2],ids);c=s[t+'proposal_shift'];c.update(published=len(actual),not_in_stale=len(actual-other),stale_not_published=len(other-actual),same=len(actual&other),waves=1)
                            newmask=np.array([(int(ids[l]),int(a),int(v)) in actual-other for l,(a,v) in zip(sel,aa)],bool);c.update(real_changed_queries_gain=int((Y[newmask]>0).any(1).sum()),real_changed_queries_harm=int((Y[newmask]<0).any(1).sum()))
                            for label,where in [('rescue',(Y>0).any(1)),('harm',(Y<0).any(1))]:
                                nm=t+'new_question_'+label;poss=np.flatnonzero(newmask&oldkeep[sel]&current_keep&where)
                                if len(poss) and nm not in ex:
                                    u=int(poss[0]);l=sel[u];ex[nm]=dict(source=i,wave=j,root=int(ids[l]),goal=int(gg[l]),requests=aa[u].tolist(),base_z=int(zb[l]),real_z=ZZ[u].tolist(),signed=Y[u].tolist(),old_votes=[int(ops['relative'][l]),int(ops['crossover'][l])],current_votes=choices[u].tolist(),prospective_difference=pd[u].tolist(),priority=float(priorities[u]),after_seen_difference=int(observed[u]),stale_pair_present=False)
                        stale[k]=Learner.restore({n:v.copy() for n,v in m.pack().items()})
                        if j==nw-1 and len(sel):
                            error=np.abs(observed-hy);first=int(error.argmax());same=np.flatnonzero(((aa>=0).sum(1)==(aa[first]>=0).sum())&(np.arange(len(aa))!=first));idsdel=[('surprising',first)]
                            if len(same):idsdel.append(('expected',int(same[error[same].argmin()])))
                            for label,fid in idsdel:
                                clone=restore(m);mask=np.arange(len(sel))!=fid;clone.record(X,base,pr,sel[mask],aa[mask],Y[mask],MM[mask],ids);clone.refresh((j+1)%cfg['epoch']==0);deleted[k,label]=clone;removed[t+label]=dict(root=int(ids[sel[fid]]),pair=aa[fid].tolist(),raw=ZZ[fid].tolist(),base=int(zb[sel[fid]]),actual=Y[fid].tolist(),pre_delta=pd[fid].tolist(),pre_gate=float(gate[fid]),error=float(error[fid]),spent=int(cost[fid].sum()))
                    prevmark=m.marker.copy();prevanchors=m.anchor_ids.copy();m.record(X,base,pr,sel,aa,Y,MM,ids);m.refresh((j+1)%cfg['epoch']==0)
                    if (j+1)%cfg['epoch']==0:
                        c=s[t+'memory_'+ar];c.update(refresh=1,marker_replaced=int((prevmark!=m.marker).sum()),anchor_slots_changed=int((prevanchors!=m.anchor_ids).sum()),fresh_slots=int(m.active[:,6:].sum()))
                if ph=='practice':continue
                pin=pred['inquire'];cd={a:pred[a]['choice'] for a in AR};cd.update(direct=pin['votes'][:,0],mediated=pin['votes'][:,1],fixed_mix=pick(pin['mu'].mean(1),allow),before_practice=pick(base.mean(2),allow),relative386=ops['relative'],narrow386=ops['crossover'],current=ops['retained385']);ys={};ret={}
                for role,ch in cd.items():
                    tag=t+role+'_';eq(ch,pre[tag+'candidate']);zz,_,mm=run_take(ix,ch);y=delta(zb,zz,gg);eq(y,after[tag+'y']);eq(zz,after[tag+'z']);assert done['scores'][k][role]==y.sum();ys[role]=y;c=s[t+ph+'_'+role];c.update(stats(y));c.update(actions=int((ch>=0).sum()),t3_changed=int(mm[:,0].sum()))
                    actorsel=actors[k,role].third(go,bobs,req,ob,e2,inc,live&~imm,candidate=True);want=inc.copy();want[at]=ch;eq(actorsel,want)
                if ph=='trial':
                    for role in ROLES:assert ad[t+role]==bool(role=='current' or ys[role].sum()>max(0,ys['current'].sum()))
                    continue
                panel[k+str(j)]={r0:int(ys[r0].sum()) for r0 in ROLES}
                for role,ch in cd.items():
                    used=role if ad[t+role] else 'current';ret[role]=ys[used];eq(ret[role],after[t+role+'_used_y']);eq(cd[used],pre[t+role+'_retained']);s[t+'deployed_'+role].update(stats(ret[role]))
                    got=actors[k,role].third(go,bobs,req,ob,e2,inc,live&~imm);want=inc.copy();want[at]=cd[used];eq(got,want)
                yz=np.empty((len(at),4),int);mz=np.empty((len(at),4,len(iq.MN)),bool);za=yz.copy()
                for a in range(4):
                    zz,_,m=run_take(ix,np.where(nom==a,-1,a));yz[:,a]=delta(zb,zz,gg);za[:,a]=zz;mz[:,a]=m
                eq(za,after[t+'measured_z']);good=(allow&(yz>0)).any(1);blindk=s[t+'challenge'];blindk.update(sites=len(at),possible=int(good.sum()),old_both_keep=int(oldkeep.sum()),rescue_old_keep=int((oldkeep&good).sum()),joint_orig_possible=int(((ys['relative386']>0)|(ys['narrow386']>0)).sum()))
                for ar in ROLES:
                    c=s[t+'from_common_keep_'+ar];y=ys[ar][oldkeep];c.update(stats(y));c.update(actions=int((cd[ar][oldkeep]>=0).sum()))
                for a,b0 in [('inquire','uniform'),('inquire','hard'),('inquire','direct'),('inquire','mediated'),('inquire','fixed_mix'),('inquire','before_practice'),('inquire','current')]:
                    c=s[t+'vs_'+a+'_'+b0];c.update(stats(ys[a]-ys[b0]));c.update(different=int((cd[a]!=cd[b0]).sum()),deployed_delta=int((ret[a]-ret[b0]).sum()))
                for ar in AR:
                    key=k,ar;m=models[key];pr=pred[ar];kk=allow;actual_m=np.stack([mz[:,a,m.marker[a]] for a in range(4)],1);stat=s[t+'marker_'+ar];stat.update(n=int(kk.sum()),squared=float(((pr['pm'][kk]-actual_m[kk])**2).sum()),constant_squared=float(((np.broadcast_to(m.m0,kk.shape)[kk]-actual_m[kk])**2).sum()))
                    for c0,vv in [('direct',pr['mu'][:,0]),('mediated',pr['mu'][:,1]),('blend',pr['v'])]:
                        ca=s[t+'effect_prediction_'+ar+'_'+c0]
                        for a,b0 in PAIRS:
                            samp=allow[:,b0] if a<0 else allow[:,a]&allow[:,b0];yd=(yz[:,a] if a>=0 else 0)-yz[:,b0];est=(vv[:,a] if a>=0 else 0)-vv[:,b0];acc(ca,est[samp],yd[samp])
                m=models[k,'inquire'];allpost=np.stack([mz[:,a,m.marker[a]] for a in range(4)],1);oracle_value=np.where(allpost,pin['state'][:,:,1],pin['state'][:,:,0]);unseen=pick(oracle_value,allow)
                nd=np.stack([base[:,a,1]+m.enc(X,a,.25)@narrow[k][a] for a in range(4)],1);plain=pick(nd.clip(-1,1),allow)
                for nm,ch in [('same_width_direct',plain),('known_post_only_diagnostic',unseen)]:
                    c=s[t+nm];y=expect(yz,ch);c.update(stats(y));c.update(actions=int((ch>=0).sum()),different_vs_mediated=int((ch!=cd['mediated']).sum()),net_vs_mediated=int((y-ys['mediated']).sum()))
                for (kk,ar,stamp),md in snaps.items():
                    if kk==k:
                        pp=md.predict(X,base,allow)['choice'];cc=s[t+'time_'+ar+'_'+stamp];cc.update(stats(expect(yz,pp)));cc.update(actions=int((pp>=0).sum()))
                oq=m.predict(X,base,allow,draw);qi,qa,qw,_=select('inquire',allow,oq['votes'],oq['probs'],lot,ties,cfg['deposit']//cfg['max_route']);active=nset(qi[qw==2],qa[qw==2],ids)
                for (kk,label),md in deleted.items():
                    if kk!=k:continue
                    pp=md.predict(X,base,allow,draw);ch=pp['choice'];yy=expect(yz,ch);y=ys['inquire'];ci,ca,cw,_=select('inquire',allow,pp['votes'],pp['probs'],lot,ties,cfg['deposit']//cfg['max_route']);alt=nset(ci[cw==2],ca[cw==2],ids);c=s[t+'deletion_'+label];c.update(stats(y-yy));c.update(different=int((cd['inquire']!=ch).sum()),real_full_actions=int((cd['inquire']>=0).sum()),probe_new_from_full=len(active-alt),probe_lost_from_full=len(alt-active),future_panels=1)
                    for sign,mask in [('gain',y>yy),('loss',y<yy)]:
                        name=t+'deletion_'+label+'_'+sign;idx0=np.flatnonzero(mask)
                        if name not in ex and len(idx0):
                            l=idx0[0];ex[name]=dict(source=i,held_root=int(ids[l]),goal=int(gg[l]),with_query=int(cd['inquire'][l]),without_query=int(ch[l]),baseline=int(zb[l]),all_z=za[l].tolist(),signed_with=int(y[l]),signed_without=int(yy[l]),removed=removed[t+label])
            assert opened==set(rt),(len(opened),len(rt))
            if ph=='practice' and (j+1)%cfg['epoch']==0:seal(f'epoch_{j+1:03}')
    return dict(source=i,roots=len(usedroots),counts=s,physical=phys,accepted=ad,panels=panel,examples=ex,removed=removed)
def main():
    a=argparse.ArgumentParser();a.add_argument('--run',default='run1');q=a.parse_args();r=E/q.run;exit=js(r/'exit.json');assert exit['complete'];cfg=js(r/'start.json')['cfg'];out=r/'report';out.mkdir();tot=0;cc=defaultdict(Counter);ph=defaultdict(Counter);ad=Counter()
    with ProcessPoolExecutor(max_workers=min(4,len(cfg['sources']))) as pool:
        for row in pool.map(check,[(r,i) for i in cfg['sources']]):
            save(out/(str(row['source'])+'.json'),row);tot+=row['roots'];ad.update(row['accepted'])
            for k,v in row['counts'].items():cc[k].update(v)
            for k,v in row['physical'].items():ph[k].update(v)
            print('source',row['source'],'roots',row['roots'],flush=True)
    assert set(ph)==set(exit['physical']) and all(v==Counter(exit['physical'][k]) for k,v in ph.items())
    save(out/'summary.json',dict(roots=tot,counts=cc,physical=ph,accepted=ad));print('verified',tot,flush=True)
if __name__=='__main__':main()
