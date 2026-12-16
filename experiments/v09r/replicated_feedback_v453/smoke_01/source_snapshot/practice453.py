from model453 import *
import gzip,time
def uniq(v):return list(dict.fromkeys(map(int,v)))
def draw(rng,nums,n):return list(map(int,rng.permutation(nums)[:n]))
def choose_sample(rng,E,m,k,qset):
    all0=list(E.ids);prior=uniq([E.F,m['q'],m['oq'],m['a'],m['fix'],m['riv'],*qset,k['a']])
    rem=[n for n in all0 if n not in prior];old=draw(rng,[n for n in rem if n<16],4);new=draw(rng,[n for n in rem if n>=16],5)
    # Alternate old/new when space is short, then fill unused slots uniformly.
    inter=[a for i in range(max(len(old),len(new))) for v in (old,new) for a in v[i:i+1]]
    ids=uniq(prior+inter);left=[n for n in rem if n not in ids];return (ids+draw(rng,left,WIDTH))[:WIDTH]
def case_data(s,j,vv,net,kind,rng,note,ct):
    from world453 import open_case
    bundle=open_case(j,s,vv,note,ct)
    if bundle is None:ct['prefix_skipped']+=1;return None
    P,st,E,h,lp,first=bundle;F=E.F;spent=int(st[1]);aa=atoms(net,h,E,lp)
    m=preplan(E,spent,aa);k=preplan(E,spent,aa,True)
    oldq=P.question(st,'full')[0] if kind=='field' else -1
    qs=uniq([m['q'],m['oq'],k['q']]+([oldq] if oldq>=0 else [])) if kind=='field' else uniq([m['q'],m['oq'],rng.choice(E.ids[E.ids!=F])])
    acts=choose_sample(rng,E,m,k,qs) if kind=='train' else []
    note('before453',dict(F=F,ids=E.ids,programs=[E.ps[int(a)] for a in E.ids],first=first,spent=spent,main=m,restricted=k,oldq=oldq,questions=qs,training_nominees=acts))
    rec=[measured(E,t,qs,note,'probe',ct) for t in (101,102,103,104)];ct['contexts']+=1;ct['context_questions']+=len(qs);ct['paid_shadow_forks']+=len(qs)*R
    ct['with_new_legal']+=int(max(E.ids)>=16);ct['main_question_new']+=int(m['q']>=16)
    if kind=='train':
        target=[measured(E,t,acts,note,'target',ct) for t in range(400,400+NY)]
        idx=[E.pos[a] for a in acts];n=len(acts);x=np.zeros((WIDTH,A),'f4');x[:n]=E.features[idx];l=np.zeros((WIDTH,5),'f4');l[:n]=lp[idx]
        count=np.zeros((WIDTH,5),'i1');fee=np.zeros(WIDTH,'f4');mask=np.arange(WIDTH)<n;anc=np.zeros(WIDTH,bool)
        for i,a in enumerate(acts):
            count[i]=np.bincount([r[a][1]+2 for r in target],minlength=5);fee[i]=np.mean([r[a][2] for r in target]);anc[i]=a==F
        ct['target_action_pairs']+=n;ct['new_action_targets']+=sum(a>=16 for a in acts)
        return [dict(h=h.astype('f2'),x=x.astype('f2'),lp=l.astype('f2'),m=mask,cnt=count,fee=fee.astype('f2'),anchor=anc,qx=E.features[E.pos[q]].astype('f2'),
                q=q,sym=np.asarray([r[q][0] for r in rec],'i1')) for q in qs]
    oldst=P.ask(st,oldq) if oldq>=0 else st
    oldnom=P.view(oldst)['nom'];routes=[]
    for ri,row in enumerate(rec):
        q=m['q'];oq=m['oq'];s2=row[q][0];b=m['buy'];ob=m['obuy'];a=m['a'];n=int(m['table'][s2]);on=int(m['otable'][row[oq][0]])
        ks=row[k['q']][0]
        rr=[(q,n) if b else (-1,a),(oq,on) if ob else (-1,a),(oq,on) if b else (-1,a),(q,m['fix']) if b else (-1,a),
            (q,n),(q,m['fix']),(oq,on),(-1,a),(k['q'],int(k['table'][ks])) if k['buy'] else (-1,k['a'])]
        routes.append(rr)
    note('nominated453',dict(new=routes,old=[oldq,oldnom]))
    # After all nominations are sealed, actually run distinct complete policies, including shadow programmes with common disturbances.
    noms=uniq([F,oldnom]+[n for rr in routes for _,n in rr]);conf=[measured(E,t,noms,note,'confirm',ct) for t in range(130,134)]
    orig=P.seal(oldst,oldnom);oldpol=[oldq,int(oldnom),int(orig[1]),int(orig[3]),int(orig[2]),int(orig[5])]
    result=[]
    for ri,rr in enumerate(routes):
        pol=[]
        for q,n in rr:
            bill=spent+(rec[ri][q][2] if q>=0 else 0)
            sg=sum(v[n][1] for v in conf) if n!=F else 0
            c=bill+(sum(v[n][2] for v in conf) if n!=F else 0)
            assert c<=BUD
            pol.append([q,n,n if sg>0 else F,bill,c,sg])
        result.append(pol)
    note('sealed453',dict(replicates=result,v451=oldpol))
    futacts=uniq([F,m['fix'],m['riv'],oldpol[2]]+[p0[2] for rr in result for p0 in rr])
    fut=[measured(E,t,futacts,note,'future',ct) for t in range(270,302)]
    ys={a:np.array([v[a][1] for v in fut],'i1') for a in futacts}
    pol=np.array([*result[0],oldpol],'i2');rep=np.array(result,'i2')
    o=np.array([v[m['q']][0] for v in rec],'i1');pair=np.stack([ys[m['riv']],ys[m['fix']]])
    return dict(F=F,first=first,oldcount=sum(E.ids<16),newcount=sum(E.ids>=16),policy=pol,Y=np.stack([ys[i[2]] for i in pol]),rep=rep,
        rep_y=np.array([[ys[p0[2]].mean() for p0 in rr] for rr in rep],'f4'),o=o,pr=m['prob'],post_obs=m['next_prob'][o],
        rival=m['riv'],fixed=m['fix'],picked=m['q'],pair_y=pair,pt0=m['prior'],pt=m['cond'][o],yd0=m['prior_dist'],yd=m['cond_dist'][o],
        would_buy=m['buy'],topv=m['topv'])
def worker(args):
    part,i,win,dd,cp,n,end=args;kind=part.split('_')[-1];folder=Path(dd);ct=Counter();src=Source(i,part,folder);net=load(cp)
    rng=np.random.default_rng(SEED+377*i+30101*win+101*int(kind=='field')+int(part.startswith('smoke')));rows=[]
    raw=folder/f'raw_{i}.jsonl.gz'
    with gzip.open(raw,'xt',encoding='utf8',compresslevel=1) as out:
        def note(k,z):out.write(p.enc([k,z])+'\n')
        for s,boards in src.cases(win,n,ct,end):
            note('source453',s);pairs,_=p.old.inherited(s,boards,src.stuff,note,ct)
            for b,(j,line) in enumerate(pairs):
                vv=line[1]
                if not vv['g']:continue
                key=[int(s['root']),s['k'],win,i,s['h'],b];note('case453',key)
                z=case_data(s,j,vv,net,kind,rng,note,ct)
                if z is not None:
                    for rec in (z if kind=='train' else [z]):
                        rows.append(dict(root=key[0],k=s['k'],loc=np.asarray(key[2:],'i4'),**rec))
                note('end453',key)
    file=folder/f'data_{i}.npz';np.savez_compressed(file,**({k:np.stack([v[k] for v in rows]) for k in rows[0]} if rows else {}))
    return dict(i=i,rows=len(rows),file=file.name,data=p.dig(file),raw=p.dig(raw),counts=dict(ct))
