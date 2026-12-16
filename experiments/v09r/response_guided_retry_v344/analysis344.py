"""Stored-only audit: replay proposal readings from weights, outcomes from physical traces; zero tasks."""
from pathlib import Path
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import json,gzip,csv,hashlib,math
E=Path(__file__).resolve().parent;R=E/'run1';ROOT=E.parents[2];P=E.parent/'owner_referral_v343';C=json.loads((E/'contract.json').read_bytes())
BR='FTU';AR='FTUO';HASK=('F','I','T','U','K_next')
def rd(p):return json.loads(p.read_bytes())
def save(p,x):
    with p.open('x',encoding='utf8') as f:json.dump(x,f,ensure_ascii=False,allow_nan=False,indent=2,default=lambda z:z.item())
def stream(p):
    with gzip.open(p,'rt',encoding='utf8') as f:
        for l in f:yield json.loads(l)
def soft(x):
    t=np.exp(x-x.max(axis=-1,keepdims=True));return t/t.sum(axis=-1,keepdims=True)
def label(z,y,g):return 1 if z&~y else 0 if (y&g) and not(z&g) else 2
def allowed(z,y):return [g for g in (1,2) if not g&z and label(z,y,g)!=0]
def audit_path(e):
    t=e['tr'];s=e['rc'];assert t and all(q[0][0]==i for i,q in enumerate(t))
    z=int(not any(r[7] for r in t) and not any(t[-1][8]))+2*int(not any(r[6] for r in t))
    assert z==e['z'] and [s['x'],s['k'],s['executed']]==t[0][:3] and s['b']!=s['k'] and s['submitted']==(s['b'] if s['b'] is not None else s['k'])
def actseq(t):return tuple(q[2] for q in t)
def rcateg(a,b):return 0 if a==b else 2 if a[0]!=b[0] else 1
def stats(z,y,g):
    return dict(rescue=int(label(z,y,g)==0),harm=int(bool(z&~y)),gain=int(y!=z and (y&z)==z),loss=int(z!=y and (y&z)==y),trade=int((y&z) not in (y,z)),same=int(y==z),both=int(y==3),timely=int(bool(y&1)),intact=int(bool(y&2)))
def g0s(y):return tuple(i for i in (1,2) if y&i)
def inp(p):
    k=np.array([q[1] for q in p]);x=np.asarray([q[0][1:8] for q in p],dtype='f')
    return np.column_stack((np.tanh(x/4),np.eye(4,dtype='f')[k])),k
def opening(weights,x,k,ordinary=False,cal=None):
    with np.load(weights) as w:
        h=x
        for j in (0,2):h=np.tanh(h@w[f'{j}.weight'].T+w[f'{j}.bias'])
        h=h@w['4.weight'].T+w['4.bias']
    z=soft(h[:,:4]);cond=soft(h[:,4:].reshape(-1,4,4,4));joint=z[:,None,:,None]*cond;n=len(x);ii=np.arange(n)
    gain=np.zeros((n,4,2),dtype='f');harm=np.zeros((n,4),dtype='f')
    for a in range(4):
        for b in range(4):
            if a&~b:harm+=joint[:,:,a,b]
            else:
                for ig,g in enumerate((1,2)):
                    if g&b&~a:gain[:,:,ig]+=joint[:,:,a,b]
    d=joint.sum(2)-z[:,None,:]
    unless=gain-harm[:,:,None]
    if ordinary:
        benefit=np.stack((d[:,:,1]+d[:,:,3],d[:,:,2]+d[:,:,3]),axis=2);u=d@np.array([0,1,1,2],dtype='f')
    else:benefit=unless;u=benefit.max(2)
    u[ii,k]=-1e6;b=u.argmax(1);jj=benefit[ii,b].argmax(1);g=1<<jj
    pg=gain[ii,b,jj];ph=harm[ii,b];p=np.stack((pg,ph,np.maximum(0,1-pg-ph)),axis=1)
    o=dict(b=b,g=g,p=p,u=u[ii,b])
    if cal:
        with np.load(cal) as w:
            v=np.column_stack((x,np.eye(4,dtype='f')[b],g==1,np.ones(n))).astype('f')
            o['q']=soft(np.log(np.maximum(p,1e-7))+v@w['w'])
    return o,cond
def response(t):
    a=np.zeros((14,9),dtype='f')
    for j,r in enumerate(t):
        a[j,0]=1.;a[j,1+r[2]]=1.;a[j,5:]=[np.tanh(r[4]/4),np.tanh(r[5]/8),r[6],r[7]]
    return a
def netscores(i,a,X,S):
    with np.load(R/f'{i}_ask_{a}.npz') as w:
        if a=='T':ctx=np.zeros((len(X),48),dtype='f')
        else:
            ss=S[:,:1] if a=='I' else S
            clk=np.broadcast_to(np.arange(ss.shape[1],dtype='f')[None,:,None]/13,(len(S),ss.shape[1],1))
            h=np.tanh(np.concatenate((ss,clk),-1)@w['frame.weight'].T+w['frame.bias'])
            att=(h@w['weight.weight'].T+w['weight.bias'])[:,:,0]
            att=soft(np.where((ss[:,:,0]+ss[:,:,9])>0,att,-1e8));ctx=np.concatenate((h[:,0],(h*att[:,:,None]).sum(1)),1)
        h=np.concatenate((X,ctx),axis=1)
        for j in (0,2):h=np.tanh(h@w[f'head.{j}.weight'].T+w[f'head.{j}.bias'])
        h=(h@w['head.4.weight'].T+w['head.4.bias']).reshape(-1,4,15)
        m=soft(h[:,:,:3]);py=(m[:,:,:,None]*soft(h[:,:,3:].reshape(-1,4,3,4))).sum(2)
    return m,py
def openingcheck(i,held):
    rr=list(held);x,k=inp([held[r]['pub'] for r in rr]);tot=0;oldcond=None
    for a in (*AR,'K',*(a+'_mid' for a in AR)):
        arm=a[0];old=a=='K';cal=None
        if old or (a in BR):cal=P/'run1'/f'{i}_D_verify.npz' if old else R/f'{i}_{a}_verify.npz'
        wt=P/'run1'/f'{i}_D_final.npz' if old else R/(f'{i}_{arm}_mid.npz' if '_mid' in a else f'{i}_{arm}_opening.npz')
        pred,cond=opening(wt,x,k,arm=='O',cal)
        for key,v in pred.items():
            raw=[held[r]['q'][a][key] for r in rr]
            assert np.allclose(v,raw,atol=4e-6),(i,a,key,np.max(np.abs(np.asarray(raw)-v)))
        if old:oldcond={r:cond[j] for j,r in enumerate(rr)}
        tot+=len(rr)
    return oldcond,tot
def analysis(i):
    S=defaultdict(Counter);bill={a:Counter() for a in AR};physical=defaultdict(Counter);roots=defaultdict(set)
    case={};out=defaultdict(dict);held={};heldout={};heldq={};heldhit={};seqphase=None;oldgoals={};initial={};asked=None;rr=[];ph='';ballot={a:Counter(rescue=0,harm=0) for a in ('K',*AR)}
    kept=None;sealed=False;klive=None;examples={};sourceend=None;eligible_by=Counter();done_blocks=Counter()
    def charge(a,ns):bill[a].update(episodes=1,steps=ns)
    def start(phase,rs):
        nonlocal ph,rr,out,asked
        assert not rr;ph=phase;rr=rs;out=defaultdict(dict);asked=None
        for r in rs:assert r not in roots[phase];roots[phase].add(r)
    def flush():
        nonlocal rr,out,asked
        if not rr:return
        if ph in ('common','practice','held'):
            assert asked is not None
            for r in rr:
                plans=case.get(r,{});o=out[r];b1=initial[r][0];base=o[None];first=o[b1];z=base['z'];y1=first['z'];gs=allowed(z,y1);s0=actseq(base['tr']);s1=actseq(first['tr']);k=base['rc']['k'];rem=set(range(4))-{k,b1}
                assert set(plans)==(set(['common'] if ph=='common' else HASK if ph=='held' else BR) if gs else set())
                assert set(o)==({None,b1}|(rem if ph=='held' else {q['b'] for q in plans.values()}))
                S[ph+'/first'].update(n=1,eligible=bool(gs),first_named=label(z,y1,initial[r][1])==0,first_harm=bool(z&~y1),same_first=s0[0]==s1[0])
                for a,p in plans.items():
                    b,g=p['b'],p['g'];assert b in rem and g in gs
                    y=o[b]['z'];st=stats(z,y,g);m2=rcateg(s0,actseq(o[b]['tr']));extra=any(label(z,y,gg)==0 for gg in gs)
                    S[ph+'/retry/'+a].update(n=1,extra_any=extra,steps=len(o[b]['tr']),immediate=m2==2,delayed=m2==1,**st)
                    if 'p' in p:
                        q=S[ph+'/retry/'+a];q['pred_rescue']+=p['p'];q['pred_harm']+=p['h']
                    if ph=='held':
                        sub='identical' if s0==s1 else 'later_only' if s0[0]==s1[0] else 'changed_first'
                        S['by_first/'+sub+'/'+a].update(n=1,extra_any=extra,**st)
                if ph!='held':
                    for a in BR:
                        charge(a,len(base['tr']));charge(a,len(first['tr']))
                        if gs:charge(a,len(o[plans['common' if ph=='common' else a]['b']]['tr']))
                else:
                    heldout[r]=o;heldq[r]=plans
                    if gs:
                        rescue=lambda p:label(z,o[p['b']]['z'],p['g'])==0
                        opp=any(label(z,o[b]['z'],g)==0 for b in rem for g in gs)
                        c=S['held/opportunity'];c.update(eligible=1,possible=opp)
                        sub=s0[0]==s1[0] and stats(z,y1,initial[r][1])['gain']==0
                        if sub:c.update(first_no_gain_same_act=1,first_no_gain_same_act_possible=opp)
                        for key,p in plans.items():
                            if sub:c['similar_rescue_'+key]+=rescue(p)
                            if rescue(p):assert opp
                        for a in ('T','I','U','K_next'):
                            p=plans['F'];q=plans[a];a0,a2=rescue(p),rescue(q)
                            c=S['retry_pair/F-'+a];c.update(n=1,diff_message=p['b']!=q['b'],diff_goal=p['g']!=q['g'],F_only=a0 and not a2,other_only=a2 and not a0,both=a0 and a2,neither=not a0 and not a2,
                                F_only_harm=bool(z&~o[p['b']]['z']) and not z&~o[q['b']]['z'],other_only_harm=bool(z&~o[q['b']]['z']) and not z&~o[p['b']]['z'])
                            if a=='T' and a0!=a2:
                                kind='full_only' if a0 else 'terminal_only';a1=plans['F'];a2p=plans['T']
                                if kind not in examples:examples[kind]=dict(i=i,r=r,k=k,z=z,b1=b1,actual_B=s0,actual_first=s1,first_result=y1,full=a1,terminal=a2p,after_full=o[a1['b']]['z'],after_terminal=o[a2p['b']]['z'])
        elif ph=='verify':
            for r in rr:
                o=out[r];z=o[None]['z'];msgs=case[r];assert set(o)=={None}|{p[0] for p in msgs.values()}
                for a,(b,g) in msgs.items():
                    y=o[b]['z'];charge(a,len(o[None]['tr']));charge(a,len(o[b]['tr']));S['verify/'+a].update(n=1,**stats(z,y,g))
        elif ph=='whole':
            for r in rr:
                o=out[r];z=o[None]['z'];p=case[r];msgs=p['msgs'];assert set(o)==set(msgs.values()) and msgs['B'] is None
                for a in ('K',*AR):
                    b=msgs[a];y=o[b]['z'];lab=label(z,y,p['goals'][a]);ballot[a].update(rescue=lab==0,harm=lab==1)
                for a in AR:
                    for b in (None,msgs['K'],msgs[a]):charge(a,len(o[b]['tr']))
        done_blocks[ph]+=1;rr=[];out=defaultdict(dict);asked=None
    single=None
    for q in stream(R/f'{i}.jsonl.gz'):
        e=q['ev'];r=q.get('r')
        if e=='origin':klive=q['K343'];org=q
        elif e=='initial_questions':
            flush();start(q['ph'],q['rr'])
            for r,b,g in zip(rr,q['b'],q['g']):
                initial[r]=(b,g)
                if ph=='held':assert sealed and (b,g)==(held[r]['q']['K']['b'],held[r]['q']['K']['g'])
        elif e=='next_questions':
            assert q['ph']==ph and rr==q['rr'] and asked is None
            ej=[]
            for j,r in enumerate(rr):
                b=initial[r][0];o=out[r];assert set(o)=={None,b}
                if allowed(o[None]['z'],o[b]['z']):ej.append(j)
            assert ej==q['eligible'] and len(q['q'])==len(ej)
            for j,p in zip(ej,q['q']):case[rr[j]]=p
            asked=True;eligible_by[ph]+=len(ej)
        elif e=='single':
            assert single is None and r not in roots['ordinary'];roots['ordinary'].add(r);single=q
        elif e=='path':
            audit_path(q);pp=q['phase'];b=q['rc']['b'];ns=len(q['tr']);physical[pp].update(episodes=1,steps=ns)
            if pp=='identity':
                assert q['tr']==out[r][None]['tr'] and b is None;continue
            if pp=='ordinary':
                assert single['r']==r and b==(None if single['b']<0 else single['b']);charge('O',ns);single=None;continue
            assert pp==ph and r in roots[ph] and b not in out[r];o=out[r]
            if ph in ('common','practice','held'):
                if b is None:assert not o and asked is None
                elif b==initial[r][0]:assert set(o)=={None} and asked is None
                else:assert asked and (ph=='held' or any(b==p['b'] for p in case[r].values()))
            if b is not None:assert o[None]['rc']['x']==q['rc']['x'] and o[None]['rc']['k']==q['rc']['k']
            o[b]=q
        elif e=='fit':
            assert ph==q['ph']
            if ph in ('common','practice'):assert q['priced']==2*len(rr)+sum(bool(case.get(r)) for r in rr)
            flush();assert single is None and q['bill']==bill
        elif e=='verify_ask':
            flush();start('verify',q['rr'])
            for j,r in enumerate(rr):case[r]={a:(q['bs'][a][j],q['gs'][a][j]) for a in BR}
        elif e=='whole_choices':
            flush();start('whole',[r]);case[r]=q
        elif e=='retain':
            flush();assert ballot==q['ballot']
            v0={a:c['rescue']-c['harm'] for a,c in ballot.items()};v0['B']=0;kept={a:max(('K','B',a),key=v0.get) for a in AR};assert kept==q['live']
        elif e=='held_opening':
            assert not sealed and kept is not None and r not in held;held[r]=q
            for a in ('K',*AR):
                f=q['q'][a];send=f['q'][0]>f['q'][1] if a!='O' else f['u']>0
                assert q['msgs'][a]==(f['b'] if send and (a!='K' or klive) else None)
                if a!='K':
                    for key in (a+'_mid',a+'_raw'):
                        qq=q['q'][a if key.endswith('_raw') else key];assert q['msgs'][key]==(qq['b'] if qq['u']>0 else None)
        elif e=='sealed_openings':
            assert len(held)==q['n']==1152 and q['live']==kept and not sealed;sealed=True
        elif e=='end':flush();sourceend=q
        else:raise ValueError(e)
    assert [len(roots[a]) for a in ('common','practice','verify','whole','held')]==[3072,2304,1152,384,1152]
    assert sum(map(len,roots.values()))==len(set.union(*roots.values())) and kept==sourceend['live'] and sourceend['bill']==bill
    phys=sum(physical.values(),Counter());assert len(roots['ordinary'])==sourceend['ordinary_roots'] and phys==sourceend['cost']==rd(R/f'{i}.json')['cost']
    old_cond,nopen=openingcheck(i,held);base_cases=[];xx=[];ss=[]
    for r,q in held.items():
        o=heldout[r];msgs=q['msgs'];z=o[None]['z'];k=q['pub'][1]
        assert set(o)=={None}|(set(range(4))-{k}) and q['pub']==[o[None]['rc']['x'],k]
        F={};oldr=heldq[r];b1,g1=initial[r];z1=o[b1]['z'];ab=actseq(o[None]['tr'])
        if oldr:
            x,k0=inp([q['pub']]);xx.append(np.r_[x[0],np.eye(4)[b1],np.eye(4)[z],np.eye(4)[z1]].astype('f'));ss.append(np.column_stack((response(o[None]['tr']),response(o[b1]['tr']))));base_cases.append(r)
        G=any(y['z']!=z and (y['z']&z)==z for y in o.values());S['opening/scope'].update(n=1,can_gain=G)
        F['B']=(None,0);F['K']=(msgs['K'],q['q']['K']['g']);F['K_all']=(b1,g1)
        for a in AR:
            g=q['q'][a]['g'];F[a+'_draft']=(msgs[a],g);F[a+'_raw']=(msgs[a+'_raw'],g);F[a+'_all']=(q['q'][a]['b'],g)
            F[a+'_mid']=(msgs[a+'_mid'],q['q'][a+'_mid']['g'])
            F[a]=F[a+'_draft'] if kept[a]==a else F[kept[a]]
        for a,(b,g) in F.items():
            yy=o[b];y=yy['z'];aa=actseq(yy['tr']);cat=rcateg(ab,aa);S['opening/'+a].update(n=1,messages=b is not None,changed_first=cat==2,changed_later=cat==1,**stats(z,y,g))
            if G and a.endswith('_all'):
                co=S['proposal_gap/'+a];tr=stats(z,y,g)
                co.update(n=1,wrong_same_first=not tr['gain'] and cat!=2,wrong_changed_first=not tr['gain'] and cat==2,benefit_unnamed=tr['gain'] and not tr['rescue'],named=tr['rescue'])
        for a in (*AR,'F_draft','F_all'):
            for ref in (['K','T','U','O'] if a=='F' else ['T_draft','U_draft'] if a=='F_draft' else ['K_all','T_all','U_all'] if a=='F_all' else ['K']):
                rz=o[F[ref][0]]['z'];yy=o[F[a][0]]['z'];S['opening_pair/'+a+'-'+ref].update(n=1,**stats(rz,yy,0))
    # Independent reading of all acquisition logits and prediction errors on the SAME two options.
    X=np.stack(xx);seq=np.stack(ss);tbl={a:netscores(i,a,X,seq) for a in ('F','T','I')};NQ=0
    rng=np.random.default_rng((C['seed']+i)*71+3)
    for j,r in enumerate(base_cases):
        o=heldout[r];z=o[None]['z'];b1,g1=initial[r];ys=o[b1]['z'];gs=allowed(z,ys);q=heldq[r];rem=sorted(set(range(4))-{b1,o[None]['rc']['k']});random_b=int(rng.choice(rem));ab=actseq(o[None]['tr'])
        for a in HASK:
            mp,py=(None,old_cond[r][:,z,:]) if a=='K_next' else (tbl['T' if a=='U' else a][0][j],tbl['T' if a=='U' else a][1][j])
            opts={(b,g):float(sum(float(py[b,y]) for y in range(4) if label(z,y,g)==0)) for b in rem for g in gs}
            v,b,g=max((v,-b,-g) for (b,g),v in opts.items() if a!='U' or b==random_b);p=q[a];b=-b;g=-g
            assert (b,g)==(p['b'],p['g']) or (np.isclose(opts[p['b'],p['g']],v,atol=2e-6) and (a!='U' or p['b']==random_b))
            assert abs(opts[p['b'],p['g']]-p['p'])<4e-6 and abs(sum(py[p['b'],y] for y in range(4) if z&~y)-p['h'])<4e-6
            if mp is not None:assert np.allclose(mp[p['b']],p['route'],atol=5e-6)
            NQ+=1
            if a=='U':continue
            for b in rem:
                y=o[b]['z'];ms=rcateg(ab,actseq(o[b]['tr']));c=S['model/'+a];c.update(options=1,outcome_correct=int(int(py[b].argmax())==y),outcome_nll=-math.log(max(float(py[b,y]),1e-12)),safe_brier=sum((v-(label(z,y,g)==0))**2 for (bb,g),v in opts.items() if bb==b)/len(gs))
                if mp is not None:c.update(route_correct=int(mp[b].argmax()==ms),route_nll=-math.log(max(float(mp[b,ms]),1e-12)))
    return dict(i=i,world=org['world'],params=org['params'],opening_params=org['opening_params'],cost=phys,bill=bill,physical=physical,kept=kept,K343_active=klive,ballot=ballot,opening_reconstructed=nopen,second_reconstructed=NQ,ordinary_n=len(roots['ordinary']),stats=S,examples=examples)
def main():
    native=rd(R/'exit.json');assert native['complete'];assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==v for p,v in rd(R/'start.json')['pins'].items())
    with ProcessPoolExecutor(max_workers=4) as pool:ss=list(pool.map(analysis,C['sources']))
    S=defaultdict(Counter);cost=Counter();bill={a:Counter() for a in AR};physical=defaultdict(Counter)
    for x in ss:
        cost.update(x['cost'])
        for a,y in x['stats'].items():S[a].update(y)
        for a,y in x['physical'].items():physical[a].update(y)
        for a,y in x['bill'].items():bill[a].update(y)
    assert native['cost']==cost and len(set(b['episodes'] for b in bill.values()))==1
    save(E/'results.json',dict(native=native,pooled=S,bill=bill,physical=physical,sources=ss))
    with (E/'comparison.csv').open('x',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f);w.writerow(['stage','policy','n','messages_or_additional_trials','named_safe_rescues','any_prior_goal_harmed','net','both_goals','timely','intact'])
        for ph,roles in [('held/retry/',HASK),('opening/',('B','K',*AR,*(a+'_draft' for a in AR),*(a+'_raw' for a in AR),*(a+'_mid' for a in AR),*(a+'_all' for a in ('K',*AR))))]:
            for a in roles:
                x=S[ph+a];w.writerow([ph.strip('/'),a,x['n'],x['n'] if ph.startswith('held') else x['messages'],x['rescue'],x['harm'],x['rescue']-x['harm'],x['both'],x['timely'],x['intact']])
    print('verified',len(ss),'sources',cost,'opening forecasts',sum(x['opening_reconstructed'] for x in ss),'next proposals',sum(x['second_reconstructed'] for x in ss))
if __name__=='__main__':main()

