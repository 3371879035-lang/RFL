"""All plans and available forecasts are written before finishing any experiment. Ground truth enters only below the seal."""
from arena389 import np,Counter,K,ROLES,save,dump,side,oldkey,jj,signY,json,gzip,receipt_arrays
from copy import deepcopy
def experiment(s,S,d,rng,ph,j):
    train=ph=='practice';cost=Counter();ar={};after={};quad=[];ordsel={};keys=set();planned=[];quadmeta=[];byk={};summ={}
    for k in K:
        z=S[k];m=s.br[k];ids=z['ids'];n=len(ids);ii=np.arange(n);g=z['g'];v=z['v'];ac=z['acts'];al=z['allow'];roots=z['ky']
        for nm,val in dict(id=ids,goal=g,nom=z['nom'],allow=al,t=z['t'],ky=np.asarray(roots,int).reshape(-1,4),**{'v_'+r:x for r,x in v.items()},**{'a_'+r:x for r,x in ac.items()}).items():ar[k+'_'+nm]=val
        if k in getattr(s,'prev',{}):
            old=s.prev[k].predict(z['t'],g,z['nom'],z['prior']);prev_req=np.c_[np.zeros(n),np.where(al,old,-np.inf)].argmax(1)-1
        else:old=v['linked'];prev_req=ac['linked']
        ar[k+'_prior_revision_action']=prev_req;ar[k+'_prior_revision_v']=old
        diff=np.zeros(n,bool)
        for r in ('old','point','linked'):diff|=ac[r]!=ac['current']
        risk=np.abs(v['linked']-v['old']);lot=rng.random(n);tie=rng.random((n,4));random_a=np.where(al,tie,-1).argmax(1);active_a=np.where(al,risk+1e-9*tie,-1).argmax(1)
        rz=np.argsort(lot,kind='stable');cap=min(n,s.cfg['n_quad']);nr=(cap+1)//2 if train else cap
        choose=[(int(i),int(random_a[i]),'uniform') for i in rz[:nr]]
        if cap>nr:
            remaining=rz[nr:];ordr=np.argsort(-risk[remaining,active_a[remaining]],kind='stable')
            choose += [(int(i),int(active_a[i]),'prediction_disagreement') for i in remaining[ordr[:cap-nr]]]
        osel=ii[diff];osel=rng.permutation(osel)[:s.cfg['n_check']] if train else ii
        ordsel[k]=np.asarray(osel,int);ar[k+'_ordinary_selected']=ordsel[k]
        for i in osel:
            for a in {-1,*[int(l[i]) for l in ac.values()]}:keys.add(roots[i]+(a,))
            if not train:keys.add(roots[i]+(int(prev_req[i]),))
        for i,a,why in choose:
            o,q,e=z['O'][i],z['Q'][i],z['A'][i];u=int(rng.choice([v0 for v0 in range(4) if v0!=q[0]]))
            ky0=roots[i];ky1=(ky0[0],u,*ky0[2:]);rec=dict(k=k,i=i,root=ky0[0],g=int(g[i]),a=a,why=why,q0=u,q1=q[1],q2=q[2])
            planned.append((k,i,a,ky0,ky1,rec));quadmeta.append(rec)
            for ky in (ky0,ky1):
                for v0 in (-1,a):keys.add(ky+(v0,))
    save(d/'requests.json',quadmeta) # planned early/late actions fixed before seeing altered prefixes
    for k,i,a,ky0,ky1,rec in planned:
        O,Q,A=s.open_prefix(ky1[0],ky1[1:]);cost['changed_preview_steps']+=len(A);rec['reached']=len(O)==4;rec['o1']=O;rec['sub1']=Q;rec['exe1']=A
        if rec['reached']:byk.setdefault(k,[]).append((i,a,ky0,ky1,rec,O,Q,A))
    for k,records in byk.items():
        z=S[k];m=s.br[k];I=np.array([r[0] for r in records]);ac=np.array([r[1] for r in records]);goal=z['g'][I];O,Q,A=zip(*[r[5:] for r in records]);t1,nom1,b1,al1,_,_=s.anchor_values(k,O,Q,A,goal)
        v1=dict(old=b1,**{r:h.predict(t1,goal,nom1,b1) for r,h in m.h.items()})
        for l,(i,a,_,__,rec,*_) in enumerate(records):
            rule=s.old[k].cards.get(oldkey(rec['g'],a));rec['old_sides']=None if rule is None else [bool(side(t0[np.newaxis,:38],rule)[0]) for t0 in (z['t'][i],t1[l])]
            rec['same_menu']=bool(al1[l,a]);rec['default1']=bool(nom1[l]==a);rec['terms']={r:m.h[r].co.get(oldkey(rec['g'],a),{}).get('terms',[]) for r in ('point','linked')}
            rec['pred']={r:[float(z['v'][r][i,a]),float(v1[r][l,a])] for r in v1};rec['t1']=jj(t1[l])
    dump(d/'issued.npz',ar);save(d/'hypothesis_predictions.json',quadmeta)
    res={}
    with gzip.open(d/'actual_routes.jsonl.gz','xt',encoding='utf8',compresslevel=1) as log:
        for ky in sorted(keys):
            bits,tr,rc=s.factorial_route(ky[0],ky[1:]);res[ky]=(bits,len(tr),tr,rc);cost['physical_routes']+=1;cost['physical_full_route_steps']+=len(tr)
            log.write(json.dumps([ky,bits,tr,rc],separators=(',',':'))+'\n')
    qout=[]
    for k,i,a,ky0,ky1,r in planned:
        z=S[k];m=s.br[k];y=[];b4=[];logical=0
        for pos,ky in enumerate((ky0,ky1)):
            b,nb,tr,rc=res[ky+(-1,)];v,na,tr2,rc2=res[ky+(a,)];logical+=nb+na
            assert tr[:3]==tr2[:3] and rc[:3]==rc2[:3]
            if len(tr)>3:assert tr[3][:2]==tr2[3][:2]
            actual=receipt_arrays(tr,rc);wanted=(z['O'][i],z['Q'][i],z['A'][i]) if pos==0 else (r['o1'],r['sub1'],r['exe1'])
            assert actual==wanted
            if len(tr)>3 and tr[3][1]==a:assert b==v and tr==tr2
            y.append(signY(b,v,r['g']));b4.append([b,v])
        qout.append(dict(root=r['root'],k=k,raw=b4,y=y,steps=logical));cost[k+'_quad_questions']+=1;cost[k+'_quad_logical_steps']+=logical
        if train and r['reached']:
            m.hist.append((z['t'][i],np.array(r['t1'],np.int16),z['nom'][i]!=a,not r['default1'],r['pred']['old'][0],r['pred']['old'][1],*y,r['g'],a))
    save(d/'quad_feedback.json',qout)
    for k in K:
        z=S[k];m=s.br[k];osel=ordsel[k];ac=z['acts'];raw={};dur={};gg=z['g'][osel];inc=ac['current'][osel];roots=[z['ky'][i] for i in osel]
        def zr(aa):return np.array([res[ky+(int(a),)][:2] for ky,a in zip(roots,aa)],int).reshape(-1,2).T
        bs,bsteps=zr(np.full(len(osel),-1));after[k+'_keep']=bs;after[k+'_keep_steps']=bsteps;score={}
        for r in ROLES+([] if train else ['prior_revision']):
            a=(ar[k+'_prior_revision_action'] if r=='prior_revision' else ac[r])[osel];bits,steps=zr(a);y=np.array([signY(b,v,g) for b,v,g in zip(bs,bits,gg)],int);raw[r]=y;dur[r]=steps
            after[k+'_'+r+'_bits']=bits;after[k+'_'+r+'_y']=y;after[k+'_'+r+'_steps']=steps;score[r]=int(y.sum())
        for r in ('old','point','linked'):
            diff=ac[r][osel]!=inc;a=ac[r][osel]
            # Logical cost of all actions needed to compare two policies against a measured keep, deduplicated within each ticket.
            steps=bsteps+(inc>=0)*dur['current']+((a>=0)&(a!=inc))*dur[r]
            cost[k+'_'+r+'_ordinary_compare_steps']+=int(steps.sum());cost[k+'_'+r+'_disagreement_trials']+=int(diff.sum())
            if train and diff.any():m.tr[r].observe(z['gs'][r][osel][diff],(raw[r]-raw['current'])[diff])
        cost[k+'_ordinary_sites']+=len(z['ids']);cost[k+'_ordinary_measured']+=len(osel);summ[k]=score
        if train and (j+1)%s.cfg['refit']==0:
            if not hasattr(s,'prev'):s.prev={}
            s.prev[k]=deepcopy(m.h['linked']);m.fit()
    if train and (j+1)%s.cfg['refit']==0:s.freeze(f'practice_{j+1:03}')
    dump(d/'action_feedback.npz',after);return dict(cost=dict(cost),scores=summ)
