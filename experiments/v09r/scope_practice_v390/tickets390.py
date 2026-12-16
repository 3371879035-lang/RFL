"""Model chooses tests from paid prefixes; terminal paths never open before forecasts and ordinary choices are sealed."""
from arena390 import *
from model390 import utility,default,gate_features,yof
from inquiry390 import priorities,directed
from learner389 import encode,menu
def lookup(acts,scores):
    n=len(acts);return scores[np.arange(n),np.maximum(acts,0)]*(acts>=0)
def evrow(P,l,a,goal):
    return dict(ps=P['ps'][l],rs=P['rs'][l,a],cb=P['cb'][l],cr=P['cr'][l,a],wb=P['wb'][l],wr=P['wr'][l,a],
                pb=P['pb'][l],r=P['r'][l,a],ve=P['ve'][l,a],v=P['v'][l,a],net=P['net'][l,a],equal=P['equal'][l,a],scalar=P['scalar'][l,a])
def experiment(s,S,d,rng,ph,j):
    cfg=s.cfg;train=ph=='practice';blind=ph=='blind';cost=Counter();issu={};FB={};states={};tickets=[];duals={};wanted=set();ordsel={};prefix={};preview_orders={};snap={};payload={};sums={}
    for k in K:
        z=S[k];g=z['g'];n=len(g);al=z['allow'];key=k+'_';p={ar:s.md[k,ar].predict(z['t'],g) for ar in ('active','uniform')};av=p['active'];uv=p['uniform'];v=dict(active=av['v'],uniform=uv['v'],**{'global':av['net']},equal=av['equal'],scalar=av['scalar'])
        old=z['acts'];inc=old['checked_linked'] if s.ad9[k] else old['current'];a=dict(inc389=inc,previous389=old['checked_linked'],retained387=old['retained387']);gs={}
        for ar in INNER:
            c=pick(v[ar],al);a[ar]=c;gs[ar]=design(v[ar],inc,c,g);a['checked_'+ar]=s.verify[k,ar].vote(gs[ar],c,inc)
        states[k]=(p,v,a,gs);ii=np.arange(n);order=rng.permutation(n);ores=rng.permutation(n)[:cfg['n_check']] if train else ii;ordsel[k]=ores
        for l in ores:
            for c in {-1,*[int(c[l]) for c in a.values()]}:wanted.add(z['ky'][l]+(c,))
        ta=rng.random((n,4));tu=rng.random((n,4));rtie=rng.random((n,4,4));nom0=np.asarray(z['Q'])[:,0]
        ru=np.where(np.arange(4)!=nom0[:,None],tu,-1).argmax(1);ra=np.where(al,ta,-1).argmax(1);short=order[:cfg['preview_sites']];audit_order=rng.permutation(n)[:cfg['n_evaluate']]
        # Each lane has a distinct account, no fee advantage from physical sharing.
        credit={}
        for ar in ('active','uniform'):
            cr=s.credit[k,ar] if train else 0;credit[ar]=int(cr+cfg['credit'])
        plans=[(int(l),u) for l in short for u in range(4) if u!=nom0[l]];preview_orders[k]=plans
        snap[k]=(order,ru,ra,rtie,short,audit_order,credit)
        for nm,vv in dict(id=z['ids'],g=g,t=z['t'],nom=z['nom'],ky=z['ky'],allow=al,osel=ores,**{'a_'+r:c for r,c in a.items()},**{'v_'+r:w for r,w in v.items()}).items():issu[key+nm]=np.asarray(vv)
    save(d/'preview_issued.json',{k:[[int(S[k]['ids'][l]),u] for l,u in p] for k,p in preview_orders.items()})
    def peek(k,l,u):
        ky=list(S[k]['ky'][l]);ky[1]=u;ky=tuple(ky)
        if ky not in prefix:
            prefix[ky]=s.open_prefix(ky[0],ky[1:]);cost['physical_preview_steps']+=len(prefix[ky][1])
        return ky,prefix[ky]
    for k in K:
        z=S[k];p,v,ac,_=states[k];order,ru,ra,tieb,short,au,credit=snap[k];active=[];allp=[];charged=0
        for l,u in preview_orders[k]:
            ky,(o,q,e)=peek(k,l,u);charged+=len(q)
            if len(o)==4:allp.append((l,u,ky,o,q,e))
        changed={}
        if allp:
            I=np.array([el[0] for el in allp]);g=z['g'][I];xx=encode(*[list(e) for e in zip(*[v[3:] for v in allp])]);alt=s.md[k,'active'].predict(xx,g);al=z['allow'][I];rank={};pref=[]
            for neutral in (False,True):
                b,zz,sc,dsx,cross,dis=priorities(p['active'],alt,I,al,ac['inc389'],tieb,neutral);rr=[]
                for m,(l,u,*_) in enumerate(allp):
                    for a in np.flatnonzero(al[m]):
                        rr.append((int(dis[m,a]),int(cross[m,a]),float(sc[m,a]),float(tieb[l,u,a]),int(l),int(u),int(a)))
                rank[neutral]=sorted(rr,reverse=True)
                if not neutral:
                    pref=[dict(i=int(l),u=int(u),a=int(a),distance=float(ds0),comp_keep=b[m,a].tolist(),comp_repair=zz[m,a].tolist(),score=float(sc[m,a]),cross=bool(cross[m,a]),dispute=bool(dis[m,a])) for m,(l,u,*_) in enumerate(allp) for ds0 in [dsx[m]] for a in np.flatnonzero(al[m])]
            changed={(r['i'],r['u'],r['a']):r for r in pref}
        else:rank={False:[],True:[]}
        cap=min(len(short),max(0,(credit['active']-charged)//(4*cfg['max_route'])));nrand=(cap+2)//3
        chosen=directed(short,cap,nrand,rank[False],ru,ra);shadow=directed(short,cap,nrand,rank[True],ru,ra)
        un=min(len(order),credit['uniform']//(4*cfg['max_route']+3));modes=dict(active=chosen,uniform=[(int(l),int(ru[l]),int(ra[l]),'random') for l in order[:un]])
        if not train:
            modes['neutral_query']=shadow
            # Separate pre-drawn uniform test. Independent of scope and recent feedback.
            rrA=rng.random((len(au),4));rrU=rng.random((len(au),4));AA=np.where(z['allow'][au],rrA,-1).argmax(1);UU=np.where(np.arange(4)!=np.asarray(z['Q'])[au,0,None],rrU,-1).argmax(1)
            modes['audit']=[(int(l),int(u),int(a),'audit') for l,u,a in zip(au,UU,AA)]
        neutralset={(l,u,a) for l,u,a,_ in shadow};meta=dict(credit=credit,preview_steps=charged,nrandom=nrand,shadow=shadow,candidates=len(changed))
        save(d/(k+'_scope_plan.json'),meta)
        for ar,items in modes.items():
            for l,u,a,why in items:
                ky=z['ky'][l];fixed=tuple((ky[0],u,*ky[2:]));g=int(z['g'][l]);t=dict(k=k,l=l,root=int(ky[0]),g=g,a=a,u=u,ky=ky,alt=fixed,why=why,arm=ar,neutral_would_ask=(l,u,a) in neutralset,reason=changed.get((l,u,a)))
                tickets.append(t);wanted|={path+(v0,) for path in (ky,fixed) for v0 in (-1,a)}
        cost[k+'_active_preview']=charged
    save(d/'tickets_before_terminals.json',tickets)
    # Open only remaining changed prefixes after nomination. No changed endpoint can enter a forecast.
    for t in tickets:
        _,route=peek(t['k'],t['l'],t['u']);t['reached']=len(route[0])==4
    for k in K:
        z=S[k];nat=states[k][0];rr=[(j,t) for j,t in enumerate(tickets) if t['k']==k and t['reached']];uniq=list(dict.fromkeys((t['l'],tuple(t['alt'])) for jj,t in rr));index={key:i for i,key in enumerate(uniq)};inds=[l for l,_ in uniq];xx=encode(*[list(v) for v in zip(*[prefix[key] for l,key in uniq])]) if uniq else np.empty((0,z['t'].shape[1]),int)
        for ar in ('active','uniform'):
            alt=s.md[k,ar].predict(xx,z['g'][inds]) if uniq else None;records=[]
            for jj,t in rr:
                l=t['l'];a=t['a'];u=index[l,tuple(t['alt'])];r0=evrow(nat[ar],l,a,t['g']);r1=evrow(alt,u,a,t['g']);records.append((jj,r0,r1,u))
            if records:
                pre=k+'_'+ar+'_';payload[pre+'ix']=np.array([v[0] for v in records])
                for nm in records[0][1]:payload[pre+nm]=np.asarray([[v[1][nm],v[2][nm]] for v in records])
                if ar=='active':
                    payload[k+'_t1']=np.array([xx[v[3]] for v in records]);payload[k+'_reachable_ix']=payload[pre+'ix']
    dump(d/'ordinary_before.npz',issu);dump(d/'forecasts_before.npz',payload)
    res={}
    with gzip.open(d/'native_routes.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
        for ky in sorted(wanted):
            b,tr,rc=s.factorial_route(ky[0],ky[1:]);res[ky]=(b,len(tr),tr,rc);cost['physical_terminal_routes']+=1;cost['physical_terminal_steps']+=len(tr);f.write(json.dumps([ky,b,tr,rc],separators=(',',':'))+'\n')
    bits=[];bills=[]
    for t in tickets:
        k=t['k'];z=S[k];l=t['l'];ar=t['arm'];raw=[];steps=0
        for i,key in enumerate((tuple(t['ky']),tuple(t['alt']))):
            b,lb,tr,rc=res[key+(-1,)];v,lv,ta,ra=res[key+(t['a'],)];steps+=lb+lv;assert tr[:3]==ta[:3] and rc[:3]==ra[:3] and (len(tr)<=3 or tr[3][:2]==ta[3][:2])
            obs=receipt_arrays(tr,rc);expect=(z['O'][l],z['Q'][l],z['A'][l]) if i==0 else prefix[key];assert obs==expect
            if len(tr)>3 and tr[3][1]==t['a']:assert b==v and tr==ta
            raw.append([b,v])
        bits.append(raw);bills.append(steps);cost[k+'_'+ar+'_questions']+=1;cost[k+'_'+ar+'_fullsteps']+=steps
        if ar in ('uniform','audit'):cost[k+'_'+ar+'_preview']+=len(prefix[tuple(t['alt'])][1])
    bits=np.asarray(bits,int).reshape(-1,2,2);FB['quad_bits']=bits;FB['quad_steps']=np.array(bills,int)
    for k in K:
        key=k+'_';z=S[k];p,v,ac,gs=states[k];o=ordsel[k];roots=[z['ky'][i] for i in o];g=z['g'][o]
        def ends(aa):return np.array([res[ky+(int(a),)][:2] for ky,a in zip(roots,aa)],int).reshape(-1,2).T
        base,bst=ends(np.full(len(o),-1));FB[key+'keep_bits']=base;FB[key+'keep_steps']=bst;score={};ys={};steps={}
        for ar in ROLES:
            w,st=ends(ac[ar][o]);ys[ar]=yof(base,w,g);steps[ar]=st;FB[key+ar+'_bits']=w;FB[key+ar+'_steps']=st;score[ar]=int(ys[ar].sum())
        for ar in INNER:
            a=ac[ar][o];c=ac['inc389'][o];diff=a!=c;cost[key+ar+'_pairwise_checks']+=int(diff.sum());cost[key+ar+'_ordinary_logical_steps']+=int((bst+(c>=0)*steps['inc389']+((a>=0)&diff)*steps[ar]).sum())
            if train and diff.any():s.verify[k,ar].observe(gs[ar][o][diff],(ys[ar]-ys['inc389'])[diff])
        sums[k]=score;cost[key+'sites']+=len(z['ids']);cost[key+'ordinary_measured']+=len(o)
        if train:
            for ar in ('active','uniform'):
                h=s.md[k,ar];pre=k+'_'+ar+'_';spent=cost[k+'_'+ar+'_fullsteps']+cost[k+'_'+ar+'_preview'];s.credit[k,ar]+=cfg['credit']-spent;assert s.credit[k,ar]>=0;cost[k+'_'+ar+'_spent']=spent
                ix=payload.get(pre+'ix',np.array([],int));sl=np.array([x for x,jj in enumerate(ix) if tickets[jj]['arm']==ar],int)
                if len(sl):
                    idx=ix[sl];tt=[tickets[jj] for jj in idx];rr=np.array([r['l'] for r in tt]);gg=z['g'][rr];aa=np.array([r['a'] for r in tt]);bb=bits[idx,:,0];zz=bits[idx,:,1];xx=np.stack((z['t'][rr],payload[k+'_t1'][sl]),1)
                    h.pending.append(dict(id=z['ids'][rr],x=xx,g=gg,a=aa,b=bb,r=zz))
                    def ext(nm):
                        v=payload[pre+nm][sl];return v.reshape(len(sl)*2,*v.shape[2:])
                    h.observe_gates(*(ext(nm) for nm in ('cb','cr','wb','wr','ps','rs')),bb.ravel(),zz.ravel(),(aa[:,None]!=default(xx)).ravel())
                if (j+1)%cfg['refresh']==0:h.commit()
    dump(d/'actual.npz',FB);return dict(cost=dict(cost),scores=sums)
