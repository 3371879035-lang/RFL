"""Run once per split; no pilot grade code is called before decisions.json is sealed."""
import copy,itertools
from world import *
from fit import token,sign,EDGE
import learner as A
ARMS=('read','sealed','shuffled','clear','ordinary','fixed')
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def paths(split):return [split+'_'+t+'.json' for t in ('commit','grade','results')]
def model():
    m=read('model.json');rows=read('fit.json')['training']
    m['severity']=[float(np.mean([abs(np.mean(i['dy'])) for i in rows if i['hyp']==h])) if h!=1 else 0 for h in range(3)]
    return m
def admission(root):
    # First unsuccessful ordinary job on a separate tape stream. No search for effects.
    for t in range(100):
        z=rr(world(root,'1',1000+t),root,None,True)
        if z['bit']!=3:return t,z
    return None,None
def initial(root,enc):
    # Only frame 0, NOT a completed public trajectory.
    e=Port(*args(world(root,enc,1300),root),when=-1);return list(e.public()[0][1:9])
def assign(items,rng):
    # Within exact (question, rule, reserved fee, round) cells. Prefer a different root,
    # never own receipt if there is another item. Singleton identity is logged.
    from scipy.optimize import linear_sum_assignment
    n=len(items)
    c=np.array([[rng.random()+10*(i[0]==j[0])+100*(i==j) for j in items] for i in items])
    _,perm=linear_sum_assignment(c)
    assert sorted(perm.tolist())==list(range(n))
    return {i:items[j] for i,j in zip(items,perm)}
def start(m,frame,mem):
    p,old=A.enter(m,frame,mem);q,net=A.question(p,m,old=old);pre=A.action(p,m,old)
    # Signed action displacement predicted for EACH possible first genuine receipt, before reading.
    mapping=[]
    if q is not None:
        for z in range(36):
            u,w=A.receive(p,q,z,m,old,False);mapping.append(int(np.sign(A.action(u,m,old,w)-pre)))
    return dict(p=p.tolist(),old=old,q=q,net=net,pre=pre,pred=mapping)
def batch(items,frames,mems,m,split,step):
    rng=random.Random(seed(split,step,'shuffle'))
    records={}; forks={};states={};ordy={}
    # Issue ALL first questions before the simulator opens any receipts.
    for key in items:
        ent=start(m,frames[key],mems[key]);clr=start(m,frames[key],None)
        st={};before={}
        for a in ('read','sealed','shuffled','clear'):
            tok=copy.deepcopy(clr if a=='clear' else ent)
            before[a]=digest(tok)
            st[a]=dict(p=tok['p'].copy(),old=tok['old'],wd=False,want=tok['q'] is not None,
                       seen=[],trace=[],net=tok['net'])
        forks[key]=(ent,clr);states[key]=st;ordy[key]=[]
        assert len({before[a] for a in ('read','sealed','shuffled')})==1
        records[key]=dict(entry=ent,clear_entry=clr,entry_hash=digest(ent),pre_read_hash=before,rounds=[])
    for turn in range(2):
        # Follow-up menu restricted to a fresh repetition of the same question.
        # An arm sees only receipts it chose to read. Instrumentation reserves the union,
        # billed equally; a peer's query, fee, presence, stop or answer is never an input.
        todo={};blobs={};cells={}
        for k in items:
            ent,clr=forks[k];st=states[k]
            qq=ent['q'] if any(st[a]['want'] for a in ('read','shuffled')) else None
            cq=clr['q'] if st['clear']['want'] else None
            todo[k]=dict(common=qq,clear=cq,requested={a:z['want'] for a,z in st.items()})
            if qq is not None:cells.setdefault(qq,[]).append(k)
        for k in items:
            root,enc=k; ent,clr=forks[k]
            for q in set([todo[k]['common'],todo[k]['clear']])-{None}:
                L,R=pair(root,enc,2000+turn,q,m['rule'],True)
                z=receipt(L,R);blobs[k,q]=dict(public=z,symbol=token(z))
            if todo[k]['common'] is not None:
                # Unstructured extra practice: independent ordinary jobs, alternating both policies.
                l=rr(world(root,enc,2500+turn*2),root,None,True)
                r=rr(world(root,enc,2501+turn*2),root,m['rule'],True)
                ordy[k].append(dict(bits=[l['bit'],r['bit']],dy=value(r)-value(l),native_steps=len(l['state'])+len(r['state'])))
        don={}
        for q,ks in cells.items():don.update(assign(ks,rng))
        for k in items:
            ent,clr=forks[k];st=states[k];todo0=todo[k];q=todo0['common'];cq=todo0['clear']
            rec=dict(**todo0,turn=turn,actual=blobs.get((k,q)),clear_actual=blobs.get((k,cq)),donor=don.get(k),
                     stratum_size=len(cells[q]) if q is not None else 0,common_reserved_steps=28*int(q is not None),clear_reserved_steps=28*int(cq is not None))
            for a,s in st.items():
                qa=cq if a=='clear' else q
                if a=='sealed' or not s['want'] or qa is None:
                    s['want']=False;continue
                z=blobs[don[k] if a=='shuffled' else k,qa]['symbol']
                p,wd=A.receive(np.array(s['p']),qa,z,m,s['old'],s['wd'])
                s['p']=p.tolist();s['wd']=wd;s['seen'].append(z)
                decision=A.action(p,m,s['old'],wd)
                ask,net=A.question(p,m,(qa,),s['old'],wd) if turn==0 else (None,[])
                s['trace'].append(dict(p=p.tolist(),withdrawn=wd,decision=decision,followup_net=net,asked_again=ask is not None))
                s['want']=ask is not None
            records[k]['rounds'].append(rec)
    for k in items:
        ent,clr=forks[k];st=states[k];out={}
        for a,s in st.items():
            dec=A.action(np.array(s['p']),m,s['old'],s['wd'])
            out[a]=dict(dec=dec,deploy='candidate' if dec==2 else 'original',posterior=s['p'],withdrawn=s['wd'],seen=s['seen'],trace=s['trace'])
        # No evidence -> original. Ties in routine empirical comparison -> original.
        od=2 if sum(e['dy'] for e in ordy[k])>0 else 0
        out['ordinary']=dict(dec=od,deploy='candidate' if od==2 else 'original',practice=ordy[k])
        out['fixed']=dict(dec='fixed',deploy='fixed' if m['fixed'] is not None else 'original')
        records[k].update(root=k[0],enc=k[1],public_frame=frames[k],memory_in=mems[k],out=out)
        assert out['sealed']['posterior']==ent['p'] and out['sealed']['dec']==ent['pre'] and not out['sealed']['withdrawn'] and not out['sealed']['seen'] and not out['sealed']['trace']
    return records
def commits(split,m):
    roots0=roots(split);rows={};m0={};frames={};ad={}
    for root in roots0:
        t,z=admission(root);ad[root]=dict(t=t,failed=z)
        if z is None:continue
        frames[root,'1']=z['state'][0];m0[root,'1']=None
    assert len(frames)==len(roots0),'Incomplete cohort, do not replace or drop.'
    rows.update(batch(list(frames),frames,m0,m,split,1))
    order=[];new={};frames2={}
    for k,row in rows.items():
        d=row['out']['read'];mem=A.memorize(np.array(d['posterior']),m['rule'],frames[k],d['dec'],len(d['seen']))
        row['memory_out']=mem
        for enc in ('A','B'):
            key=(k[0],enc);new[key]=copy.deepcopy(mem);frames2[key]=initial(*key);order.append(key)
        assert frames2[k[0],'A']==frames2[k[0],'B']==frames[k]
    random.Random(seed(split,'opaque order')).shuffle(order)
    rows.update(batch(order,frames2,new,m,split,2))
    return dict(split=split,lock=sha('lock.json'),arms=ARMS,admission=ad,rows=list(rows.values()))
def checklock():
    l=read('lock.json')
    for f,h in l['files'].items():assert sha(f)==h,f
    for f,h in l['native_dependencies'].items():assert hashlib.sha256((HERE.parents[2]/f).read_bytes()).hexdigest()==h,f
def lock():
    if (HERE/'lock.json').exists():raise FileExistsError('Protocol lock already exists.')
    files=['world.py','fit.py','learner.py','run.py','report.py','audit.py','PROTOCOL.md','METHOD.md','manifest.json','model.json','fit.json']
    repo=HERE.parents[2]
    deps={}
    for v0 in list(sys.modules.values()):
        f=getattr(v0,'__file__',None)
        if not f:continue
        p=Path(f).resolve()
        if p.suffix=='.py' and p.is_relative_to(repo) and not p.is_relative_to(HERE):deps[p.relative_to(repo).as_posix()]=hashlib.sha256(p.read_bytes()).hexdigest()
    dump('lock.json',dict(files={f:sha(f) for f in files},native_dependencies=deps,threshold_pp=10,future=[8000,8031],root_counts={k:len(roots(k)) for k in SPLITS}))
def grade(split,m):
    cfile,gfile,rfile=paths(split);c=read(cfile);marker=read(split+'_seal.json');assert sha(cfile)==marker['sha'] and c['lock']==sha('lock.json')
    out=[]
    for row in c['rows']:
        root,enc=row['root'],row['enc'];tapes=[]
        for t in range(8000,8032):
            l,r=pair(root,enc,t,0,m['rule'],True)
            f=rr(world(root,enc,t),root,m['fixed'],True) if m['fixed'] is not None else l
            tapes.append(dict(t=t,bits=[l['bit'],r['bit'],f['bit']],receipt=receipt(l,r)))
        out.append(dict(root=root,enc=enc,tapes=tapes))
    dump(gfile,dict(commit_sha=marker['sha'],rows=out))
def wiring(m):
    traces=[]
    for root in roots('wiring'):
        a=native_oracle(root);spec=world(root,'1',0);r=rr(spec,root,m['rule'],True);assert r==rr(spec,root,m['rule'])
        for i,(x,req,b) in enumerate(zip(r['state'],r['request'],r['submitted'])):
            a0,j,l,h,d=m['rule'];assert b==(d if req==a0 and l<=x[j]<=h else req)
        traces.append(dict(root=root,oracle_equal=True,base=a,edited=r))
    assert all(len(x['edited']['hits'])>=2 for x in traces)
    dump('wiring_traces.json',traces)
def run(split):
    from report import report
    checklock();m=model()
    if split=='wiring':wiring(m)
    c,g,r=paths(split)
    if any((HERE/x).exists() for x in (c,g,r,split+'_seal.json')):raise FileExistsError('Do not overwrite a committed cohort.')
    obj=commits(split,m);dump(c,obj);dump(split+'_seal.json',dict(sha=sha(c),lock=sha('lock.json')))
    grade(split,m);report(split)
def calibration(m):
    # Distinct held calibration roots reserved in manifest, never used for fitting or selection.
    out=[]
    for root in roots('check'):
        item={}
        for enc in ('1','A','B'):
            item[enc]=[receipt(*pair(root,enc,3500+t,0,m['rule'])) for t in range(32)]
        out.append(dict(root=root,receipts=item))
    dump('calibration_check.json',out)
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='lock':
        dump('manifest.json',dict(splits={k:roots(k) for k in SPLITS},phases=dict(admission='1000:1099',entry=1300,probe=[2000,2001],ordinary='2500:2503',held_cal='3500:3531',future='8000:8031'),native_old_bases=dict(v460=[910,950,990,1030],v461=[1070,1110,1111]),base_unit=10**12))
        lock()
    elif mode=='calibration':checklock();calibration(model())
    elif mode in ('wiring','pilot'):run(mode)

