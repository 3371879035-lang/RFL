from pathlib import Path
import sys,csv,json,gzip,os,argparse
for vv in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[vv]='1'
E=Path(__file__).resolve().parent;P9=E.parent/'rival_scope_v379';sys.path.insert(0,str(P9))
from read379 import rd,nz,save,np,Counter,defaultdict,K,unpack,reconstruct,L,forecast,ProcessPoolExecutor,P7,P8
AR=('uniform','adaptive')
def tree(nodes,x):
    yp=np.zeros(len(x))
    for i,row in enumerate(x):
        if not nodes:continue
        j=0
        while 'feature' in nodes[j]:
            z=nodes[j];j=z['left' if row[z['feature']]<=z['cut'] else 'right']
        yp[i]=nodes[j]['mean'][0]
    return yp
def parent(core,v,e,g,k,sw,t8,yes):
    vec=unpack(v);x=np.c_[core,vec,vec*(2*e.astype(int)-1)[:,None],vec*np.where(g==1,1.,-1.)[:,None]]
    pb=reconstruct(x,sw,k+'_inquiry_joint_');s=pb@L;val=s[:,:,2]-s[:,:,0];ii=np.arange(len(x));val[ii,v[:,9]]=-np.inf;b=val.argmax(1)+1;q=forecast(pb,b,v[:,9],g,t8[k+'_matched'])[2] if yes[k+'_matched'] else s[ii,b-1];return b,b*(q[:,2]>q[:,0]),q
def one(arg):
    root,i=arg;world=root/str(i);cfg=rd(root/'start.json')['cfg'];sw=nz(P7/'run1'/str(i)/'frozen.npz');sw.update({k.replace('_live_','_proposal_'):v for k,v in sw.items() if '_live_' in k});t8=nz(P8/'run1'/str(i)/'frozen.npz');yes=rd(P8/'run1'/str(i)/'adopt.json');fr=rd(world/'frozen.json');ok=rd(world/'adopt.json')
    data=defaultdict(Counter);phys=defaultdict(Counter);eg={};pan=[];seen=set()
    for ph,j in [('practice',h) for h in range(cfg['waves'])]+[('trial',0)]+[('blind',h) for h in range(cfg['blind_panels'])]:
        d=world/f'{j:02}_{ph}';early=nz(d/'early.npz');parents=nz(d/'parent_issued.npz');fact=nz(d/'factual.npz');q=nz(d/'inquiries_before_alternative.npz');issue=nz(d/'issued_packs.npz');raw=nz(d/'observed.npz');done=rd(d/'done.json')
        with np.load(d/'before.npz') as f:roots=f['root'];g0=f['goal'];assert np.array_equal(f['notice_mask'],early['paid']>=3)
        assert not set(roots)&seen;seen.update(roots);co=done['physical'];phys['training' if ph=='practice' else ph].update(co)
        tr={}
        with gzip.open(d/'routes.jsonl.gz','rt',encoding='utf8') as f:
            for line in f:
                typ,l,e,a,z,v=json.loads(line);key=typ,l,e,a;assert key not in tr;tr[key]=(z,v)
        tail=nz(d/'tail.npz')['root_z_steps'];assert len(tail)+len(roots)==co['opened'] and co['steps']==sum(len(path) for z,path in tr.values())+tail[:,2].sum()+co['overhead']
        train=ph=='practice';blind=ph=='blind'
        for k in K:
            t=k+'_';es=early[t+'early'];old=parents[t+'parent'];nom=parents[t+'obs'][:,9];ii=np.arange(len(es));bbb,par,pval=parent(parents[t+'core'],parents[t+'obs'],es,g0,k,sw,t8,yes)
            assert np.array_equal(par,old) and np.array_equal(bbb,parents[t+'b'])
            assert np.array_equal(fact[k],[tr['factual',h,int(e),int(a)][0] for h,(e,a) in enumerate(zip(es,old))]);fail=(fact[k]&g0)==0;perm=early['perm'];sel=q[t+'selected'];limit=cfg['tickets'] if train else cfg['held_tickets'];assert np.array_equal(sel,perm[fail[perm]][:limit]);nn=len(sel);aa=np.arange(nn);zp=fact[k][sel];g=g0[sel];x=q[t+'history'];assert (zp&g==0).all()
            menu=issue[t+'menu'];extra=issue[t+'extra'];ecf=issue[t+'cf_parent'];ob=issue[t+'cf_obs'];need=ecf>=0;cmds={nm[len(t+'c_'):]:c for nm,c in q.items() if nm.startswith(t+'c_')}
            if need.any():
                orig=parents[t+'core'][sel[need]];cf=issue[t+'cf_core'][need];delta=cf-orig;assert np.all(delta[:,43]==1-2*es[sel[need]].astype(int)) and np.count_nonzero(np.delete(delta,43,axis=1))==0
                bcf,pcf,_=parent(cf,ob[need],~es[sel[need]],g[need],k,sw,t8,yes);assert np.array_equal(pcf,ecf[need])
            choice={};hit=np.zeros((nn,2),bool);steps=np.zeros((nn,2),int);geo=data[k+'/geometry']
            for ar in AR:
                p=q[t+ar+'_p'];fav=np.where(p[:,1]>p[:,0],1,np.where(p[:,1]<p[:,0],0,early['tie'][sel]));assert np.array_equal(fav,cmds[ar+'_candidate'])
                picked=early['randomside'][sel] if ar=='uniform' else np.where(early['greedy'][sel],fav,early['randomside'][sel]);assert np.array_equal(picked,cmds[ar+'_buy']);pr=q[t+ar+'_prop'];assert np.allclose(pr, .5 if ar=='uniform' else .25+.5*(picked==fav));choice[ar]=picked
                if not train:
                    parfr=fr[t+ar];mu=np.array(parfr['mu']);again=np.column_stack([(tree(z,x)+v).clip(0,1) for z,v in zip(parfr['trees'],mu)]);assert np.allclose(again,p,atol=1e-10) and np.all(cmds[ar+'_constant']==int(mu[1]>mu[0]))
            zz=raw[t+'z'];zex=raw[t+'extra_z'];ns=raw[t+'steps'];typ='practice_route' if train else 'measured_route'
            for h,l in enumerate(sel):
                fz,fp=tr['factual',l,int(es[l]),int(old[l])];assert fz==zp[h]
                for fam in range(2):
                    use=not train or any(choice[a][h]==fam for a in AR);ms=menu[h,fam];assert bool(np.all(ms>=0))==use
                    if not use:assert np.all(zz[h,fam]==-1);continue
                    if fam:
                        al=[a for a in range(5) if a!=ob[h,9]+1 and a!=ecf[h]];ex=al.pop(int(early['omit'][l]*3));assert np.array_equal(ms,[ecf[h],*al]) and ex==extra[h]
                    else:assert np.array_equal(ms,[a for a in range(5) if a!=nom[l]+1 and a!=old[l]])
                    for pidx,a in enumerate(ms):
                        z,path=tr[typ,l,int(es[l])^fam,int(a)];assert z==zz[h,fam,pidx] and len(path)==ns[h,fam,pidx] and path[0]==fp[0] and path[1][:2]==fp[1][:2]
                        if not fam:assert path[:2]==fp[:2]
                        if z&g[h] and not (fz&~z):hit[h,fam]=True
                        steps[h,fam]+=len(path)
                if blind:
                    oo,ep=tr['held_fourth',l,1-int(es[l]),int(extra[h])];assert oo==zex[h] and ep[0]==fp[0] and ep[1][:2]==fp[1][:2]
                    Ls=hit[h,0];Es=hit[h,1];Ef=bool(Es or ((oo&g[h]) and not(fz&~oo)));natural=int(zz[h,1,0]);nat=bool((natural&g[h]) and not (fz&~natural));assert not nat or Ef
                    key=('both' if Ls and Ef else 'early_only' if Ef else 'late_only' if Ls else 'neither')
                    k3=('both' if Ls and Es else 'early_only' if Es else 'late_only' if Ls else 'neither')
                    geo.update(cases=1);geo['full_'+key]+=1;geo['three_'+k3]+=1;geo['fourth_only_early']+=int(Ef and not Es)
                    _,naturalpath=tr[typ,l,1-int(es[l]),int(ecf[h])];move=fp[1][2]!=naturalpath[1][2]
                    if key=='early_only':geo['early_only_natural']+=int(nat);geo['early_only_needs_second_change']+=int(not nat);geo['early_only_actual_t1_diff']+=int(move)
                    cat=k+'/'+key+('/natural' if key=='early_only' and nat else '/combined' if key=='early_only' else '')
                    if cat not in eg:eg[cat]=dict(source=i,panel=j,root=int(roots[l]),goal=int(g[h]),factual=int(zp[h]),t1_requested_offer=int(es[l]),two_actual_t1=[fp[1][2],naturalpath[1][2]],late_requests=menu[h,0].tolist(),late_results=zz[h,0].tolist(),upstream_requests=[*menu[h,1].tolist(),int(extra[h])],upstream_results=[*zz[h,1].tolist(),int(oo)],natural_continuation=int(ecf[h]),two_reached_nominals=[int(nom[l]),int(ob[h,9])])
            assert np.array_equal(raw[t+'hit'],hit)
            if train:
                for ar in AR:
                    picked=choice[ar];yy=hit[aa,picked];data[k+'/practice/'+ar].update(tickets=nn,real_new_routes=3*nn,early=int(picked.sum()),witnesses=int(yy.sum()),steps=int(steps[aa,picked].sum()))
                continue
            for ar in AR:
                h0=hit[aa,cmds[ar+'_candidate']];h1=hit[aa,cmds[ar+'_constant']]
                if ph=='trial':
                    assert ok[t+ar]==bool(h0.sum()>h1.sum());data[k+'/adopt/'+ar].update(attempts=1,accepted=int(ok[t+ar]),trial_delta=int(h0.sum())-int(h1.sum()))
                else:
                    assert np.array_equal(cmds[ar],cmds[ar+'_candidate'] if ok[t+ar] else cmds[ar+'_constant']);pp=q[t+ar+'_p'];mu=q[t+ar+'_mu'];data[k+'/forecast/'+ar].update(n=nn,brier_l=float(np.square(pp[:,0]-hit[:,0]).sum()),brier_e=float(np.square(pp[:,1]-hit[:,1]).sum()),const_brier_l=float(np.square(mu[0]-hit[:,0]).sum()),const_brier_e=float(np.square(mu[1]-hit[:,1]).sum()),sum_l=float(pp[:,0].sum()),sum_e=float(pp[:,1].sum()))
            for nm,cmd in cmds.items():
                y=hit[aa,cmd];assert int(y.sum())==done['scores'][k][nm]
                if not blind:continue
                cn=Counter(n=nn,early=int(cmd.sum()),recoveries=int(y.sum()),steps=int(steps[aa,cmd].sum()),new_vs_coin=int((y&~hit[aa,cmds['coin']]).sum()),lost_vs_coin=int(((~y)&hit[aa,cmds['coin']]).sum()))
                data[k+'/blind/'+nm].update(cn);pan.append(dict(source=i,panel=j,history=k,method=nm,**dict(cn)))
    return i,dict(data),dict(phys),eg,pan
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',default='run1');args=ap.parse_args();r=E/args.root;done=rd(r/'exit.json');cfg=rd(r/'start.json')['cfg'];assert done['complete']
    with ProcessPoolExecutor(max_workers=min(8,len(cfg['sources']))) as p:res=list(p.map(one,[(r,i) for i in cfg['sources']]))
    cn=defaultdict(Counter);by={};examples={};pan=[]
    for i,kv,_,s,pa in res:
        for k,v in kv.items():cn[k].update(v)
        by[i]=kv;examples[i]=s;pan+=pa
    for ph in ('training','trial','blind'):
        tot=Counter()
        for _,_,c,_,_ in res:tot.update(c[ph])
        assert tot==Counter(done['physical'][ph])
    rep=r/'report';rep.mkdir();save(rep/'summary.json',dict(counts=dict(cn),physical=done['physical'],elapsed=done['elapsed']));save(rep/'sources.json',by);save(rep/'examples.json',examples)
    with (rep/'panels.csv').open('x',encoding='utf8',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(pan[0]));wr.writeheader();wr.writerows(pan)
if __name__=='__main__':main()
