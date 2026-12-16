"""Read only stored trajectories, full eligible menus, sealed forecasts and conditional rules. No environment imported."""
from pathlib import Path
import os,sys,json,csv,gzip,argparse
for s in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[s]='1'
E=Path(__file__).resolve().parent;P8=E.parent/'selection_feedback_v378';P7=E.parent/'consequence_inquiry_v377';sys.path[:0]=[str(P8),str(P7)]
from read377 import rd,nz,save,np,Counter,defaultdict,ProcessPoolExecutor,reconstruct,L,unpack
from read378 import forecast
K=('U','T');A=('ordinary','failure_uniform','failure_duel');EX=('direct','failed','not_failed')
def util(b,a,g):return np.where(b&~a,-1,(a&~b&g)!=0).astype(int)
def choose(s,r,b):
    j=s.argmax(1);v=s[np.arange(len(s)),j];return np.where(v>0,r[np.arange(len(s)),j],b)
def delta(z0,zp,zr,g):
    bit=lambda z,m:((z&m)!=0).astype(int)
    return np.c_[util(z0,zr,g)-util(z0,zp,g),bit(zr,g)-bit(zp,g),bit(zr,3^g)-bit(zp,3^g)]
def leaf(nodes,x,names):
    if not nodes:return dict(path=[],support=0)
    j=0;path=[]
    while 'feature' in nodes[j]:
        z=nodes[j];ft=z['feature'];lo=x[ft]<=z['cut'];path.append([names[ft],'<=' if lo else '>',z['cut'],float(x[ft])]);j=z['left'] if lo else z['right']
    return dict(path=path,support=nodes[j]['n'],effective=nodes[j]['neff'],index=j)
def first_div(a,b):
    i=next((j for j,(x,y) in enumerate(zip(a,b)) if x!=y),None)
    if i is None:assert a==b;return 'same'
    assert i>=2;return 'now' if i==2 else 'later'
def forecast_stats(p,y):
    return dict(n=len(y),mse_net=float(np.square(y[:,0]-p[:,0]).sum()),mse_goal=float(np.square(y[:,1]-p[:,1]).sum()),mse_other=float(np.square(y[:,2]-p[:,2]).sum()),pred_net=float(p[:,0].sum()),actual_net=float(y[:,0].sum()))
def one(a):
    rp,i=a;root=Path(rp);d0=root/str(i);done=rd(root/'exit.json');cfg=rd(root/'start.json')['cfg'];f=rd(d0/'frozen.json');ok=rd(d0/'adopt.json')
    z7=nz(P7/'run1'/str(i)/'frozen.npz');sw=dict(z7);sw.update({n.replace('_live_','_proposal_'):v for n,v in z7.items() if '_live_' in n})
    z8=nz(P8/'run1'/str(i)/'frozen.npz');ok8=rd(P8/'run1'/str(i)/'adopt.json')
    tot=defaultdict(Counter);cost=defaultdict(Counter);form={};examples={};sourcepan=[];roots_seen=set()
    for ph,w in [row for j in range(done['waves']) for row in [('life',j),('test',j)]]+[('trial',0)]+[('blind',j) for j in range(cfg['blind_panels'])]:
        d=d0/f'{w:03}_{ph}';snd=rd(d/'done.json');live=ph in ('life','test');cost['training' if live else ph].update(snd['physical']);early=nz(d/'early.npz');s=nz(d/'issued.npz');par=nz(d/'parent_outcomes.npz');raw=nz(d/'observed.npz')
        with np.load(d/'before.npz') as q:rootid=q['root'];g=q['goal'];assert np.array_equal(q['notice_mask'],early['paid_notice']>=3)
        assert len(set(rootid))==len(rootid) and not roots_seen&set(rootid);roots_seen.update(rootid)
        n=len(g);ii=np.arange(n);perm=early['perm'];u=early['uniform'];coin=early['coin'];rr=early['rank_draw']
        tr={}
        with gzip.open(d/'routes.jsonl.gz','rt',encoding='utf8') as log:
            for line in log:
                typ,l,e,act,z,path=json.loads(line);key=typ,l,e,act;assert key not in tr;tr[key]=z,path
        phys=snd['physical'];tsteps=sum(len(v[1]) for v in tr.values());tail=nz(d/'tail.npz')['root_z_steps']
        assert len(tail)+n==phys['opened'] and phys['steps']==phys['prefix_overhead']+tsteps+tail[:,2].sum()
        if live:ts=nz(d/'tickets.npz')
        for k in K:
            t=k+'_';e=early[t+'early'];r=s[t+'r'];b=s[t+'b'];p=s[t+'parent'];zpar=par[k];miss=(zpar&g)==0;ob=s[t+'obs'];nom=ob[:,9]
            vv=unpack(ob);core=early[t+'core'];xx=np.c_[core,vv,vv*(2*e.astype(int)-1)[:,None],vv*np.where(g==1,1.,-1.)[:,None]]
            pb=reconstruct(xx,sw,t+'inquiry_joint_');ps=pb@L;v=ps[:,:,2]-ps[:,:,0];v[ii,nom]=-np.inf;order=np.argsort(-v,axis=1,kind='stable')+1
            # Check categorical expectations robustly only for numerical ties in independent matrix multiplication.
            assert np.max(np.abs(v[ii,b-1]-v.max(1)))<3e-6 and np.all(r!=b[:,None]) and np.all(r!=nom[:,None]+1) and (r[:,0]!=r[:,1]).all()
            assert np.max(abs(np.take_along_axis(v,r-1,1)-np.take_along_axis(v,order[:,1:3]-1,1)))<3e-6
            cal=forecast(pb,b,nom,g,z8[t+'matched'])[2] if ok8[t+'matched'] else ps[ii,b-1];adv=cal[:,2]-cal[:,0];diff=(b*(adv>0))!=p
            assert (np.abs(adv[diff])<3e-6).all()
            typ='factual' if live else 'audit';fixed=np.array([tr[typ,l,int(ee),int(ac)][0] for l,(ee,ac) in enumerate(zip(e,p))]);assert np.array_equal(fixed,zpar)
            pf=s[t+'pF'];assert ((pf>=0)&(pf<=1)).all()
            if ph=='blind':
                ch=tot[k+'/moderator'];ch.update(n=n,actual=int(miss.sum()),pred=float(pf.sum()),brier=float(np.square(pf-miss).sum()),constant_brier=float(np.square(f['moderators'][k]['avg']-miss).sum()))
            if not live:
                menu=raw[t+'menu']
                for l in range(n):
                    assert all(tr['audit',l,int(e[l]),0 if ac==nom[l]+1 else ac][0]==menu[l,ac] for ac in range(5))
                um=util(menu[:,0,None],menu,g[:,None]);assert np.array_equal(menu[ii,p],zpar);up=um[ii,p];yr=um[ii[:,None],r];good=(yr.max(1)>0)&(up<=0)
                if ph=='blind':
                    tot[k+'/possible'].update(n=n,receivable=int(good.sum()),parent_goal_failed_and_rival_positive=int((good&miss).sum()),any_distinct_menu_positive_parent_not=int(((um.max(1)>0)&(up<=0)).sum()),parent_positive=int((up>0).sum()),parent_negative=int((up<0).sum()),parent_goal_misses=int(miss.sum()),best_possible_net=int(np.maximum(up,yr.max(1)).sum()))
            cmds={a[len(t+'cmd_'):]:v0 for a,v0 in s.items() if a.startswith(t+'cmd_')}
            for ar in A:
                key=t+ar+'_';mi=s[key+'mix'];fa=s[key+'failed'];su=s[key+'not_failed'];direct=s[key+'direct'];jo=s[key+'joined'];al=s[key+'alpha']
                assert np.allclose(mi,pf[:,None,None]*fa+(1-pf[:,None,None])*su) and np.allclose(jo,direct+al[:,:,None]*(mi-direct))
                for nm,p0 in [('joined',jo),('direct',direct),('mix',mi)]:assert np.array_equal(cmds[ar+'_'+nm],choose(p0[:,:,0],r,p))
                if live:
                    ids=ts[key+'site'];rank=ts[key+'rank'];pr=ts[key+'prob'];R=len(ids);selrank=r[ids,rank];ispros=ph=='test' or ar=='ordinary'
                    if ph=='life':
                        assert R==min(cfg['tickets'],int(miss.sum()),n);expected=perm[:R] if ar=='ordinary' else perm[miss[perm]][:R]
                        assert np.array_equal(ids,expected) and np.array_equal(rank,rr[ids]);assert R==0 or np.allclose(pr,R/(2*(n if ar=='ordinary' else miss.sum())))
                    elif R:
                        score=np.abs((direct[:,:,0]-np.maximum(0,direct[:,::-1,0]))-(mi[:,:,0]-np.maximum(0,mi[:,::-1,0])))
                        for j,group in enumerate(np.array_split(perm,R)):
                            N=2*len(group);bi=np.argmax(score[group]);flat=bi if ar=='failure_duel' and coin[j]>=.5 else int(u[j]*N)
                            assert ids[j]==group[flat//2] and rank[j]==flat%2 and np.isclose(pr[j],.5/N+.5*(flat==bi) if ar=='failure_duel' else 1/N)
                    bill=0;z=np.empty((R,3),int)
                    for j,l in enumerate(ids):
                        acs=(0,b[l],selrank[j]);assert len(set(acs))==3
                        for h,ac in enumerate(acs):
                            zr,path=tr['paid',int(l),int(e[l]),int(ac)];bill+=len(path);z[j,h]=zr
                        assert tr['paid',int(l),int(e[l]),int(p[l])]==tr['factual',int(l),int(e[l]),int(p[l])]
                    y=delta(z[:,0],zpar[ids],z[:,2],g[ids]);assert np.array_equal(z,raw[key+'results']) and np.array_equal(y,raw[key+'target'])
                    tot[k+'/practice/'+ar+'/'+ph].update(tickets=R,logical_steps=bill,factual_misses=int(miss[ids].sum()),rival_instead_positive=int((y[:,0]>0).sum()),rival_instead_negative=int((y[:,0]<0).sum()))
                    if ph=='test' and ar=='failure_duel':
                        si=s[key+'without_latest_life_site'];sr=s[key+'without_latest_life_rank'];pickchange=(si!=ids)|(sr!=rank);oldcmd=s[key+'without_latest_life_joined'];nc=cmds[ar+'_joined']
                        tot[k+'/inquiry'].update(tickets=R,pairs_changed_by_latest_failure=int(pickchange.sum()),sites_changed=int((si!=ids).sum()),same_site_switch_rival=int(((si==ids)&(sr!=rank)).sum()),all_reached=n,changed_planned_command=int((oldcmd!=nc).sum()))
                    continue
                if ph=='trial':
                    new=snd['scores'][k][ar+'_joined'];old=snd['scores'][k]['parent'];assert ok[t+ar]==(new>old)
                    tot[k+'/trial/'+ar].update(tests=1,adopted=int(new>old),net_vs_parent=new-old)
                else:
                    assert np.array_equal(cmds[ar],cmds[ar+'_joined'] if ok[t+ar] else p)
                    cmds[ar+'_assume_failure']=choose(fa[:,:,0],r,p);cmds[ar+'_hindsight_parent_F']=choose(np.where(miss[:,None],fa[:,:,0],su[:,:,0]),r,p)
                    for rank in range(2):
                        dtrue=delta(menu[:,0],zpar,menu[ii,r[:,rank]],g)
                        for nm,p0 in [('joined',jo),('direct',direct),('mix',mi),('assume_failure',fa),('hindsight_parent_F',np.where(miss[:,None,None],fa,su))]:
                            tot[k+'/forecast/'+ar+'/'+nm].update(forecast_stats(p0[:,rank],dtrue))
                    sel=(cmds[ar+'_direct']!=cmds[ar+'_mix']);tot[k+'/disagreement/'+ar].update(n=n,disagree=int(sel.sum()),alpha_sum=float(al.sum()),alpha_n=al.size,weight_above_half=int((al>.5).sum()))
            if live:continue
            for name,cmd in cmds.items():
                uc=um[ii,cmd];dv=uc-up;zc=menu[ii,cmd];changed=(cmd!=p)
                if name in snd['scores'][k]:assert int(uc.sum())==snd['scores'][k][name]
                if ph!='blind':continue
                newpos=(up<=0)&(uc>0);lost=(up>0)&(uc<=0);gain=Counter(n=n,net=int(uc.sum()),net_vs_parent=int(dv.sum()),better_than_keep=int((uc>0).sum()),worse_than_keep=int((uc<0).sum()),changes=int(changed.sum()),better_than_parent=int((dv>0).sum()),worse_than_parent=int((dv<0).sum()),new_positives=int(newpos.sum()),lost_parent_positive=int(lost.sum()),missed_goal_new_positive=int((newpos&miss).sum()),parent_kept_new_positive=int((newpos&(p==0)).sum()),rescued_goal=int((miss&((zc&g)!=0)).sum()),lost_goal=int(((~miss)&((zc&g)==0)).sum()),harm_to_neutral=int(((up==-1)&(uc==0)).sum()),neutral_to_harm=int(((up==0)&(uc==-1)).sum()))
                for fr in (-1,0,1):
                    for to in (-1,0,1):gain[f'{fr}_to_{to}']=int(((up==fr)&(uc==to)).sum())
                if name in A:
                    for l in np.flatnonzero(changed):
                        mode=first_div(tr['audit',int(l),int(e[l]),int(cmd[l])][1],tr['audit',int(l),int(e[l]),int(p[l])][1])
                        gain['physical_'+mode]+=1
                        if mode=='same':assert zc[l]==zpar[l]
                tot[k+'/blind/'+name].update(gain)
                if name in (*A,'parent','keep') or name.endswith('_joined'):sourcepan.append(dict(source=i,panel=w,history=k,policy=name,n=n,net=gain['net'],net_vs_parent=gain['net_vs_parent'],new_positives=gain['new_positives'],lost_parent_positive=gain['lost_parent_positive'],changes=gain['changes']))
                if name=='failure_duel':
                    for tag,where in [('rescued_real_failure',newpos&miss),('introduced_harm',changed&(dv<0))]:
                        ky=k+'/'+tag;hit=np.flatnonzero(where)
                        if ky not in examples and len(hit):
                            l=int(hit[0]);rank=int(np.flatnonzero(r[l]==cmd[l])[0]);key=t+'failure_duel_';md=f['models'][t+'failure_duel'];feat=s[t+'x'][l,rank]
                            examples[ky]=dict(source=i,panel=w,root=int(rootid[l]),goal=int(g[l]),p_miss=float(pf[l]),actual_parent_missed=bool(miss[l]),old_favorite=int(b[l]),parent=int(p[l]),chosen=int(cmd[l]),other=int(r[l,1-rank]),result_keep_parent_chosen=[int(menu[l,ac]) for ac in (0,p[l],cmd[l])],three_predicted_advantages={h:float(s[key+h][l,rank,0]) for h in ('failed','not_failed','direct','mix','joined')},learned_weight=float(s[key+'alpha'][l,rank]),conditional_paths={ex:leaf(md['trees'][ex],feat,f['rival_names']) for ex in ('failed','not_failed')})
    return i,dict(tot),dict(cost),examples,sourcepan
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',default='run1');args=ap.parse_args();r=E/args.root;done=rd(r/'exit.json');cfg=rd(r/'start.json')['cfg'];assert done['complete']
    with ProcessPoolExecutor(max_workers=min(8,len(cfg['sources']))) as pool:rows=list(pool.map(one,[(str(r),i) for i in cfg['sources']]))
    tot=defaultdict(Counter);sources={};example={};pan=[]
    for i,c,_,ex,pa in rows:
        for nm,values in c.items():tot[nm].update(values)
        sources[i]=c;example[i]=ex;pan+=pa
    physical={}
    for ph in ('training','trial','blind'):
        co=Counter()
        for _,_,p,_,_ in rows:co.update(p[ph])
        assert co==Counter(done[ph]);physical[ph]=dict(co)
    rep=r/'report';rep.mkdir()
    save(rep/'summary.json',dict(complete=True,waves=done['waves'],physical=physical,counts=dict(tot)))
    save(rep/'by_source.json',sources);save(rep/'examples.json',example)
    with (rep/'panels.csv').open('x',encoding='utf8',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(pan[0]));wr.writeheader();wr.writerows(pan)
if __name__=='__main__':main()
