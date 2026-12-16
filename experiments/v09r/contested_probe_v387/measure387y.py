"""Read prospective fresh actual paths and signed feedback. No simulator execution, no fitting on evaluation."""
from measure387 import E,D6,js,save,pack,eq,near,stats,delta,routes,iq,start_values,features,K,Learner,PAIRS,acc
from yoked387 import ScoreLearner
import numpy as np,argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
R=('aligned','score_only','mispaired','current')
def one(args):
    r,i,parent=args;cfg=js(r/'start.json')['cfg'];d=r/str(i);raw=pack(d/'trained_y.npz');old=js(D6/'run1'/str(i)/'frozen386.json');trained=pack(parent/str(i)/'frozen387.npz');ad=js(d/'adopt.json');hist=js(d/'matched_history.json');summary=defaultdict(Counter);phys=defaultdict(Counter);rootset=set();panel={};sample={};lib={};models={}
    for k in K:
        t=k+'_';lib[k]={m:old[t+m] for m in ('relative','crossover','retained385')}
        for role in R[:-1]:
            cls=ScoreLearner if role=='score_only' else Learner;arr={f:raw[t+role+'_'+f] for f in cls.fields};models[k,role]=cls.restore(arr)
            if role=='aligned':
                for f,x in arr.items():near(trained[t+'inquire_'+f],x)
        summary[t+'practice'].update(hist[k]['count'])
        for w in hist[k]['waves']:
            c=summary[t+'prequential'];c.update(n=w['paired'])
            for role,v in w['mse_sum'].items():c[role+'_squared']+=v
    for ph,nn in [('trial',1),('blind',cfg['blind_panels'])]:
        for j in range(nn):
            p=d/f'{j:03}_{ph}';b=pack(p/'before.npz');er=pack(p/'early.npz');b2=pack(p/'t2_issued.npz');pre=pack(p/'predictions_before_outcomes.npz');out=pack(p/'terminal.npz');tail=pack(p/'tail.npz')['root_z_steps'];real=routes(p);done=js(p/'done.json');v=done['physical'];keys=set();ids=set(b['root'].tolist()+tail[:,0].tolist());assert len(ids)==v['opened'] and not rootset.intersection(ids);rootset.update(ids)
            assert sum(len(z[1]) for z in real.values())==v['route_steps'] and v['steps']==v['prefix']+v['route_steps']+int(tail[:,2].sum());phys[ph].update(v)
            for k in K:
                t=k+'_';idx=pre[t+'elig'];al=pre[t+'allow'];ob=pre[t+'ob3'];nom=ob[idx,9];curr=pre[t+'base3'];g=b['goal'][idx];ii=np.arange(len(idx));req=b2[t+'req2'];trip=[(l,int(e),int(u)) for l,(e,u) in enumerate(zip(er[t+'e'],req))]
                xx=features(g,b2[t+'ob2'][idx],req[idx],ob[idx],pre[t+'act'][idx]);eq(xx,pre[t+'features']);base,ops=start_values(lib[k],xx,al,pre[t+'prior'],cfg['prior_mass']);near(base,pre[t+'base_heads']);pp={};ch={'current':ops['retained385']};assert np.all(curr[idx]<0)
                for role in R[:-1]:
                    pred=models[k,role].predict(xx,base,al);pp[role]=pred;ch[role]=pred['choice'];rn=t+role+'_'
                    for m in ('gate','mu','v'):near(pred[m],pre[rn+m])
                near(pp['aligned']['mu'][:,0],pp['score_only']['mu'][:,0]);near(pp['aligned']['mu'][:,0],pp['mispaired']['mu'][:,0])
                common=[(*ky,int(a)) for ky,a in zip(trip,curr)];keys.update(common);baseline=np.array([real[key][0] for key in common]);eq(baseline,out[t+'base_z']);z0=baseline[idx];sn={};rt={}
                def observed(actions):
                    vs=[]
                    for l,a in zip(idx,actions):
                        key=(*trip[l],int(a));keys.add(key);z,tr=real[key];bt=real[common[l]][1];assert tr[:3]==bt[:3] and tr[3][:2]==bt[3][:2] and tr[3][0]+[tr[3][1]]==ob[l].tolist();vs.append(z)
                    return np.array(vs,int)
                for role,a in ch.items():
                    rn=t+role+'_';eq(a,pre[rn+'candidate']);zz=observed(a);eq(zz,out[rn+'z']);y=delta(z0,zz,g);eq(y,out[rn+'y']);assert done['scores'][k][role]==int(y.sum());sn[role]=y
                    c=summary[t+ph+'_'+role];c.update(stats(y));c.update(actions=int((a>=0).sum()))
                if ph=='trial':
                    for role in R:assert ad[t+role]==bool(role=='current' or (role!='mispaired' and sn[role].sum()>max(0,sn['current'].sum())))
                    continue
                panel[k+str(j)]={name:int(y.sum()) for name,y in sn.items()}
                for role in R:
                    used=role if ad[t+role] else 'current';rt[role]=sn[used];eq(out[t+role+'_used_y'],rt[role]);eq(pre[t+role+'_retained'],ch[used]);summary[t+'used_'+role].update(stats(rt[role]))
                zmat=np.stack([observed(np.where(nom==a,-1,a)) for a in range(4)],1);eq(zmat,out[t+'measured_z']);yall=delta(z0[:,None],zmat,g[:,None]);okk=(ops['relative']<0)&(ops['crossover']<0);c=summary[t+'possible'];c.update(sites=len(ii),rescuable=int(((yall>0)&al).any(1).sum()),common_keep=int(okk.sum()))
                for role in R[:-1]:
                    pred=pp[role];x=summary[t+'effects_'+role]
                    for a,v1 in PAIRS:
                        use=al[:,v1] if a<0 else al[:,a]&al[:,v1];dp=(pred['v'][:,a] if a>=0 else 0)-pred['v'][:,v1];y=(yall[:,a] if a>=0 else 0)-yall[:,v1];acc(x,dp[use],y[use])
                for r0,r1 in [('aligned','score_only'),('aligned','mispaired'),('score_only','mispaired'),('aligned','current')]:
                    key=r0+'_vs_'+r1;z=sn[r0]-sn[r1];c=summary[t+key];c.update(stats(z));c.update(different=int((ch[r0]!=ch[r1]).sum()),used_net=int((rt[r0]-rt[r1]).sum()),proposed_new=int(((ch[r0]>=0)&(ch[r1]<0)).sum()),proposed_fewer=int(((ch[r0]<0)&(ch[r1]>=0)).sum()),common_keep_net=int(z[okk].sum()))
                    for label,sel in [('gain',z>0),('harm',z<0)]:
                        ex=t+key+'_'+label;pos=np.flatnonzero(sel)
                        if ex not in sample and len(pos):
                            l=int(pos[0]);sample[ex]=dict(root=int(b['root'][idx[l]]),source=i,goal=int(g[l]),actions=[int(ch[r0][l]),int(ch[r1][l])],actual=[int(sn[r0][l]),int(sn[r1][l])],before=int(z0[l]),alternative_final=zmat[l].tolist())
            assert keys==set(real)
    return dict(source=i,roots=len(rootset),physical=phys,counts=summary,accepted=ad,panels=panel,examples=sample)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',default='yrun1');r=E/ap.parse_args().run;start=js(r/'start.json');parent=E/start['parent'];exit=js(r/'exit.json');assert exit['complete'];dst=r/'report';dst.mkdir();cc=defaultdict(Counter);ph=defaultdict(Counter);ad=Counter();roots=0
    with ProcessPoolExecutor(max_workers=min(4,len(start['cfg']['sources']))) as pool:
        for row in pool.map(one,[(r,i,parent) for i in start['cfg']['sources']]):
            save(dst/(str(row['source'])+'.json'),row);roots+=row['roots'];ad.update(row['accepted'])
            for k,v in row['counts'].items():cc[k].update(v)
            for k,v in row['physical'].items():ph[k].update(v)
    assert set(ph)==set(exit['physical']) and all(v==Counter(exit['physical'][k]) for k,v in ph.items());save(dst/'summary.json',dict(roots=roots,counts=cc,accepted=ad,physical=ph));print('verified',roots)
if __name__=='__main__':main()
