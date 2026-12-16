"""Read only stored traces and frozen tensors, no environment or learner imported."""
from pathlib import Path
import os,sys,gzip,json,csv,argparse
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[v]='1'
E=Path(__file__).resolve().parent;P0=E.parent/'temporal_inquiry_v380';sys.path.insert(0,str(P0))
from read380 import nz,rd,save,np,Counter,defaultdict,K,unpack,reconstruct,L,forecast,ProcessPoolExecutor,P7,P8
import torch
import torch.nn.functional as tf
R=('ordinary','pooled','rfl')
def value(zp,z,g):return np.where((zp&~z)!=0,-1,(~zp&z&g)!=0).astype(int)
def flow(u):return Counter(n=len(u),gain=int((u>0).sum()),harm=int((u<0).sum()),neutral=int((u==0).sum()),net=int(u.sum()))
def prob(w,t,x,early=False):
    x=torch.from_numpy(np.ascontiguousarray(x,dtype='f'))
    for n in (0,2,4):
        x=tf.linear(x,torch.from_numpy(w[t+str(n)+'.weight']),torch.from_numpy(w[t+str(n)+'.bias']))
        if n!=4:x=tf.silu(x)
    if early:return torch.stack((x[:,:3].softmax(-1),x[:,3:6].softmax(-1)),1).numpy(),x[:,6:].softmax(-1).numpy()
    return x.softmax(-1).numpy()
def argp(p):
    s=p[...,2]-p[...,0];return np.argmax(np.c_[np.zeros(len(s)),s],1)
def anchor(core,ob,g,sw,th,ad,k,f):
    e=(core[:,43].astype(int)^f);cc=core.copy();cc[:,43]=e;vec=unpack(ob);ds=np.c_[cc,vec,vec*(2*e-1)[:,None],vec*np.where(g==1,1.,-1.)[:,None]]
    p=reconstruct(ds,sw,k+'_inquiry_joint_');s=p@L;ii=np.arange(len(g));v=s[:,:,2]-s[:,:,0];v[ii,ob[:,9]]=-np.inf;b=v.argmax(1)+1;q=forecast(p,b,ob[:,9],g,th[k+'_matched'])[2] if ad[k+'_matched'] else s[ii,b-1]
    nat=b*(q[:,2]>q[:,0]);out=np.zeros((len(g),5,3));out[:,0,1]=1;out[:,1:]=s;out[ii,b]=q;return nat,out
def material(x1,f,ob,nat,local,a,g):
    ii=np.arange(len(a));nom=ob[:,9];act=np.where(a==0,nom,a-1);base=np.where(nat==0,nom,nat-1)
    X=np.c_[x1,np.full(len(g),f),unpack(ob),np.eye(4)[base],nat==0,np.eye(4)[act],a==0,a==nat,local[ii,a],local[ii,nat]].astype('f')
    bucket=(((g==1).astype(int)*2+f)*2+(a==nat).astype(int))*5+a;return X,bucket
def resolve(p,nat,nom,f):
    ii=np.arange(len(nat));v=p[...,2]-p[...,0];v[ii,nom+1]=-np.inf
    if f==0:v[ii,nat]=0
    a=v.argmax(1);return np.where(v[ii,nat]>=v[ii,a],nat,a)
def one(arg):
    root,i=arg;w=root/str(i);run=rd(root/'exit.json');cfg=rd(root/'start.json')['cfg'];wf=run['waves'];rng0=cfg['lottery']
    wM=nz(w/'memory_frozen.npz');wL=nz(w/'late_frozen.npz');w1=nz(w/'early_frozen.npz');sw=nz(P7/'run1'/str(i)/'frozen.npz');sw.update({key.replace('_live_','_proposal_'):v for key,v in sw.items() if '_live_' in key});th=nz(P8/'run1'/str(i)/'frozen.npz');ad=rd(P8/'run1'/str(i)/'adopt.json');ok=rd(w/'adopt.json')
    co=defaultdict(Counter);phys=defaultdict(Counter);ps=[];ex={};seen=set();mx=[0.,0.];hist=set();own={}
    for k in K:
        t=k+'_';tab=nz(w/(k+'_owned_failure_memory.npz'));hcost=rd(w/(k+'_historical_cost.json'));co[t+'old_cost'].update(hcost)
        assert np.all(tab['zp']&tab['goal']==0) and np.array_equal(tab['label']-1,value(tab['zp'],tab['z'],tab['goal']))
        assert len(tab['root'])==3*hcost['tickets'];hist.update(tab['root'].tolist())
        mass=np.bincount(tab['label'],weights=tab['weight'],minlength=3)+1;ct=np.tile(3*mass/mass.sum(),(40,1));np.add.at(ct,(tab['group'],tab['label']),tab['weight']);assert np.allclose(wM[t+'pool'],ct/ct.sum(1,keepdims=True))
        # Reconstruct who paid and which original failure led to each of the three unpooled outcomes.
        packed=[]
        for j in range(rd(P0/'run2/start.json')['cfg']['waves']):
            h=P0/'run2'/str(i)/f'{j:02}_practice';q=nz(h/'inquiries_before_alternative.npz');sel=q[t+'selected'];bb=nz(h/'before.npz');par=nz(h/'parent_issued.npz');ip=nz(h/'issued_packs.npz');z=nz(h/'observed.npz');zp=nz(h/'factual.npz')[k]
            for f in (0,1):
                ix=np.flatnonzero(q[t+'c_adaptive_buy']==f);li=sel[ix];g=bb['goal'][li]
                if not len(ix):continue
                core=par[t+'core'][li];ob=ip[t+'cf_obs'][ix] if f else par[t+'obs'][li];nat,lp=anchor(core,ob,g,sw,th,ad,k,f)
                for v in range(3):
                    a=ip[t+'menu'][ix,f,v];X,grp=material(np.c_[core,np.where(g==1,1.,-1.)].astype('f'),f,ob,nat,lp,a,g)
                    packed.append((bb['root'][li],a,z[t+'z'][ix,f,v],zp[li],grp,X,1/q[t+'adaptive_prop'][ix]/(np.where(a!=nat,2/3,1.) if f else 1.)))
        for name,seq in zip(('root','mode','z','zp','group','x','weight'),zip(*packed)):
            a=np.concatenate(seq);b=tab[name];assert (np.allclose(a,b,rtol=1e-5,atol=8e-6) if name in ('x','weight') else np.array_equal(a,b)),name
    for ph,times in (('explore',wf['explore']),('practice',wf['practice']),('trial',1),('blind',cfg['blind_panels'])):
        for j in range(times):
            d=w/f'{j:03}_{ph}';b=nz(d/'before.npz');e=nz(d/'early_commit.npz');l=nz(d/'late_commit.npz');z=nz(d/'observed.npz');done=rd(d/'done.json');tail=nz(d/'tail.npz')['root_z_steps'];pco=done['physical'];phys[ph].update(pco)
            gg=b['goal'];n=len(gg);ii=np.arange(n);sel=e['sel'];ixsel=np.arange(len(sel));allids=set(b['root'].tolist())|set(tail[:,0].tolist())
            assert len(allids)==pco['opened'] and not(seen&allids) and not(hist&allids);seen.update(allids)
            rs=np.random.default_rng(np.random.SeedSequence([rng0,i,j,list(cfg['phases']).index(ph)]));assert np.array_equal(rs.random(n),b['coin'])
            sample=np.sort(rs.choice(n,min(n,cfg['tickets']),replace=False)) if ph in ('explore','practice') else ii
            assert np.array_equal(sample,sel) and np.array_equal(e['lottery'],rs.random((n,2))) and np.array_equal(e['paid']>=3,b['notice_mask'])
            routes={};ss=0;used_keys=set()
            with gzip.open(d/'routes.jsonl.gz','rt',encoding='utf8') as f0:
                for line in f0:
                    h,ea,ac,zz,tr=json.loads(line);kk=(h,ea,ac);assert kk not in routes and tr[1][0]+[tr[1][1]]==b['arr'][h].tolist()
                    routes[kk]=(zz,len(tr),tr[1][2],tr[2][2],tr[2][0]+[tr[2][1]]);ss+=len(tr)
            assert len(routes)==pco['routes'] and ss==pco['route_steps'] and pco['steps']==ss+int(tail[:,2].sum())+pco['prefix']
            for k in K:
                t=k+'_';core=e[t+'core'];es=e[t+'early'];x1=np.c_[core,np.where(gg==1,1.,-1.)].astype('f')
                assert np.array_equal(es,core[:,43]) and np.array_equal(core[:,44:48],np.eye(4)[b['offer']]) and np.allclose(core[:,48:61],unpack(b['arr']))
                nat={};modes={};attrs={};ab={};ri={};lateall={}
                def route(h,f,a):
                    key=(int(h),int(es[h])^f,int(a));used_keys.add(key);row=routes[key];assert row[4]==attrs[f][h];return row[:4]
                def arr(ll,f,aa):return np.array([route(h,f,a) for h,a in zip(ll,aa)],int).reshape(-1,4)
                c={};ep={}
                if ph!='explore':
                    for ar in R:
                        ky=t+ar;pr=e[ky+'_p'];ep[ar]=pr;c[ar]=argp(pr);assert np.array_equal(c[ar],e[ky+'_choice'])
                        if ph in ('trial','blind'):
                            rp,bp=prob(w1,ky+'_',x1,True);err=max(np.max(np.abs(rp-pr)),np.max(np.abs(bp-e[ky+'_parent_p'])));mx[0]=max(mx[0],float(err));assert err<3e-6
                for f in (0,1):
                    pre=t+str(f)+'_';li=l[pre+'ids'];expected=ii if (not f or ph=='blind') else sel if ph in ('explore','practice') else ii[np.logical_or.reduce([c[ar]==2 for ar in R])]
                    assert np.array_equal(li,expected);attrs[f]={};nat[f]=np.full(n,-1,int)
                    for ar in R:modes[ar,f]=np.full(n,-1,int)
                    if not len(li):continue
                    ob=l[pre+'obs'];na=l[pre+'natural'];lc=l[pre+'local'];attrs[f]=dict(zip(li,ob.tolist()));nat[f][li]=na
                    na0,lc0=anchor(core[li],ob,gg[li],sw,th,ad,k,f);assert np.array_equal(na0,na);err=np.max(np.abs(lc-lc0));mx[1]=max(mx[1],float(err));assert err<2e-5
                    if ph=='explore':
                        pos=np.searchsorted(li,sel);aa=l[pre+'sampled'];legal=np.broadcast_to(np.arange(5),(len(sel),5));mask=legal!=ob[pos,9,None]+1
                        if f==0:mask&=legal!=na[pos,None]
                        opts=legal[mask].reshape(len(sel),4 if f else 3);assert np.array_equal(aa,opts[ixsel,(opts.shape[1]*e['lottery'][sel,f]).astype(int)])
                        ri[f]=aa;continue
                    preds={}
                    if ph in ('trial','blind'):
                        for ar in (*R,'removed'):preds[ar]=[]
                        for a in range(5):
                            aa=np.full(len(li),a);xf,buck=material(x1[li],f,ob,na,lc,aa,gg[li]);pool=wM[t+'pool'][buck];histp=prob(wM,t+'hist_',xf)
                            for ar,feat in [('ordinary',np.zeros_like(pool)),('pooled',pool),('rfl',histp),('removed',pool)]:
                                target='rfl' if ar=='removed' else ar
                                preds[ar].append(prob(wL,t+target+'_',np.c_[xf,feat]))
                    for ar in R:
                        pr=l[pre+ar+'_p'];selmode=resolve(pr,na,ob[:,9],f);assert np.array_equal(selmode,l[pre+ar+'_response'])
                        if ph in ('trial','blind'):
                            err=np.max(np.abs(np.stack(preds[ar],1)-pr));mx[0]=max(mx[0],float(err));assert err<4e-6
                        modes[ar,f][li]=selmode
                    if ph=='blind':
                        ab[f]=resolve(np.stack(preds['removed'],1),na,ob[:,9],f);assert np.array_equal(ab[f],l[pre+'context_removed'])
                parent=arr(ii,0,nat[0]);zp=parent[:,0];assert np.array_equal(parent[:,:2],z[t+'parent_z_steps'])
                if ph=='explore':
                    for f in (0,1):
                        va=arr(sel,f,ri[f]);assert np.array_equal(va[:,:2],z[t+'random_'+str(f)]);y=value(zp[sel],va[:,0],gg[sel]);sc=flow(y);sc.update(steps=int(va[:,1].sum()));co[t+'Aalternatives'].update(sc)
                        pp=l[t+str(f)+'_history_p'];mask=(zp[sel]&gg[sel])==0
                        for tag,ms in [('ordinary',np.ones(len(sel),bool)),('real_failure',mask),('real_success',~mask)]:
                            v=co[t+'history_prediction_'+tag];v.update(n=int(ms.sum()),expected=float((pp[ms,2]-pp[ms,0]).sum()),actual=int(y[ms].sum()),prob_error=float(np.square(pp[ms]-np.eye(3)[y[ms]+1]).sum()))
                    co[t+'Aparent'].update(tickets=len(sel),steps=int(parent[sel,1].sum()));continue
                if ph=='practice':
                    for ar in R:
                        ky=t+ar;ds=[arr(sel,f,modes[ar,f][sel]) for f in (0,1)];both=np.stack(ds,1);assert np.array_equal(both[:,:,:2],z[ky+'_pair'])
                        ys=[value(zp[sel],dd[:,0],gg[sel]) for dd in ds];nn=np.vstack([np.zeros(len(sel),int),*ys]).T;chosen=nn[ixsel,c[ar][sel]]
                        out=flow(np.concatenate(ys));out.update(tickets=len(sel),logical_steps=int(both[:,:,1].sum()),distinct_extra=int(len(sel)+(modes[ar,0][sel]!=nat[0][sel]).sum()),parent_steps=int(parent[sel,1].sum()));co[ky+'_Bpractice'].update(out)
                        cc=flow(chosen);co[ky+'_Bprequential'].update(cc);ps.append(dict(source=i,stage='practice',panel=j,origin=k,role=ar,variant='issued_before_update',**dict(cc)))
                    continue
                relative={}
                for ar in R:
                    ky=t+ar;ch=c[ar];pa=parent.copy();logical=np.zeros(n,int);rm=parent.copy()
                    for f in (0,1):
                        ll=ii[ch==f+1]
                        if len(ll):pa[ll]=arr(ll,f,modes[ar,f][ll]);logical[ll]=f
                        if ph=='blind' and ar=='rfl' and len(ll):rm[ll]=arr(ll,f,ab[f][ll])
                    assert np.array_equal(pa[:,:2],z[ky+'_candidate']);yy=value(zp,pa[:,0],gg);assert int(yy.sum())==done['scores'][k][ar];good=ok[ky]
                    if ph=='trial':
                        assert good==bool(yy.sum()>0);v=flow(yy);v.update(adopt=int(good),attempts=1,logical_steps=int(pa[:,1].sum()));co[ky+'_trial'].update(v);continue
                    selused=pa if good else parent;assert np.array_equal(selused[:,:2],z[ky+'_used']) and np.array_equal(e[ky+'_used'],ch if good else np.zeros(n,int))
                    for lab,ee,pp,chh in [('candidate',yy,pa,ch),('used',value(zp,selused[:,0],gg),selused,ch if good else np.zeros(n,int))]:
                        v=flow(ee);v.update(parent=int((chh==0).sum()),original_early_react=int((chh==1).sum()),changed_early_react=int((chh==2).sum()),lost_existing_goal=int(((zp&gg!=0)&(pp[:,0]&gg==0)).sum()),lost_other=int(((zp&(3^gg)!=0)&(pp[:,0]&(3^gg)==0)).sum()),route_steps=int(pp[:,1].sum()),goal_hit=int((pp[:,0]&gg!=0).sum()),parent_goal_hit=int((zp&gg!=0).sum()))
                        if lab=='candidate':
                            forecasted=np.c_[np.zeros(n),ep[ar][:,:,2]-ep[ar][:,:,0]][ii,ch];v.update(expected=float(forecasted.sum()))
                        co[ky+'_'+lab].update(v);ps.append(dict(source=i,stage='blind',panel=j,origin=k,role=ar,variant=lab,**dict(v)))
                    z0=arr(ii,0,modes[ar,0]);z1=arr(ii,1,modes[ar,1]);zn=arr(ii,1,nat[1]);assert np.array_equal(z0[:,:2],z[ky+'_branch0']) and np.array_equal(z1[:,:2],z[ky+'_branch1']) and np.array_equal(zn[:,:2],z[t+'changed_natural'])
                    v0,ve,vs=[value(zp,dd[:,0],gg) for dd in (z0,zn,z1)];both=(ch==2)&(modes[ar,1]!=nat[1]);unique=(vs>0)&(v0<=0)&(ve<=0);ou=co[ky+'_scope'];ou.update(n=n,available=int(((v0>0)|(vs>0)).sum()),found=int((yy>0).sum()),available_either_but_missed=int((((v0>0)|(vs>0))&(yy<=0)).sum()),combined_requests=int(both.sum()),combined_early_actual_diff=int((both&(z1[:,2]!=parent[:,2])).sum()),combined_late_actual_diff=int((both&(z1[:,3]!=zn[:,3])).sum()),combined_gain=int((both&(yy>0)).sum()),combined_harm=int((both&(yy<0)).sum()),unique_joint_available=int(unique.sum()),unique_joint_found=int((both&unique).sum()),unique_joint_harm=int((both&(vs<0)&(v0>=0)&(ve>=0)).sum()))
                    for name,v in [('late_response',v0),('early_natural',ve),('both_response',vs)]:co[ky+'_factor_'+name].update(flow(v))
                    relative[ar]=(yy,value(zp,selused[:,0],gg),ch,np.where(ch==2,modes[ar,1],np.where(ch==1,modes[ar,0],nat[0])))
                    if ar=='rfl':
                        assert np.array_equal(rm[:,:2],z[ky+'_context_removed']);removed=value(zp,rm[:,0],gg);ac0=np.where(ch==2,ab[1],np.where(ch==1,ab[0],nat[0]));diff=ac0!=relative[ar][3];sg=yy-removed
                        co[ky+'_direct_memory'].update(n=n,late_requests_changed=int(diff.sum()),better=int((sg>0).sum()),worse=int((sg<0).sum()),net=int(sg.sum()),new_positive=int(((sg>0)&(yy>0)).sum()),lost_positive=int(((sg<0)&(removed>0)).sum()))
                        for nm,mask in [('joint_help',both&unique),('joint_harm',both&(vs<0)&(v0>=0)&(ve>=0)),('memory_help',diff&(sg>0)),('memory_harm',diff&(sg<0))]:
                            lab=k+'_'+nm
                            if lab not in ex and mask.any():
                                o=int(ii[mask][0]);ex[lab]=dict(source=i,panel=j,root=int(b['root'][o]),goal=int(gg[o]),early_parent=int(es[o]),commit=int(ch[o]),late_original_natural=int(nat[0][o]),late_original_model=int(modes[ar,0][o]),late_changed_natural=int(nat[1][o]),late_changed_model=int(modes[ar,1][o]),reference_removed_request=int(ac0[o]),z_parent=int(zp[o]),z_just_late=int(z0[o,0]),z_just_early=int(zn[o,0]),z_whole=int(z1[o,0]),z_selected=int(pa[o,0]),z_memory_removed=int(rm[o,0]),candidate_adopted=good)
                if ph=='blind':
                    for ar in ('ordinary','pooled'):
                        fu,ru,pc,ac=relative['rfl'];fb,rb,pb,ab0=relative[ar];diff=(pc==2)!=(pb==2);prdiff=diff|(ac!=ab0)
                        co[t+'vs_'+ar].update(n=n,early_different=int(diff.sum()),program_different=int(prdiff.sum()),candidate_better=int((fu>fb).sum()),candidate_worse=int((fu<fb).sum()),candidate_delta=int((fu-fb).sum()),used_delta=int((ru-rb).sum()))
            assert set(routes)==used_keys
    return i,dict(co),dict(phys),ps,ex,mx
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',required=True);r=E/ap.parse_args().root;run=rd(r/'exit.json');assert run['complete'];sources=rd(r/'start.json')['cfg']['sources']
    with ProcessPoolExecutor(max_workers=min(8,len(sources))) as pool:rr=list(pool.map(one,[(r,i) for i in sources]))
    stats=defaultdict(Counter);by={};phys=defaultdict(Counter);samples={};pan=[];mx=np.zeros(2)
    for i,co,pp,row,es,m in rr:
        by[i]=co;samples[i]=es;pan+=row;mx=np.maximum(mx,m)
        for k,v in co.items():stats[k].update(v)
        for k,v in pp.items():phys[k].update(v)
    for ph in run['physical']:assert Counter(run['physical'][ph])==phys[ph]
    d=r/'report';d.mkdir();save(d/'summary.json',dict(metrics=dict(stats),physical=run['physical'],seconds=run['training_seconds'],max_reconstruction_errors=mx.tolist()))
    save(d/'sources.json',by);save(d/'examples.json',samples)
    with (d/'panels.csv').open('x',newline='',encoding='utf8') as f:
        wr=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in pan for k in row)));wr.writeheader();wr.writerows(pan)
if __name__=='__main__':main()
