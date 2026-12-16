"""Read-only replay from purchased native outcomes, using batch normal equations."""
import base64
import csv
import gzip
import hashlib
import json
import math
import os
import sys
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np

E=Path(__file__).resolve().parent
ROOT=E.parents[2]
R=E/'run1'
sys.path.insert(0,str(E.parent/'revisable_proposal_v355'))
from analyze355 import check_path,effect,physical,play,positions,preferred,probs,read
C=read(E/'contract.json')
LAST=C['stages'][-1]
AR=('L','H','U')
ALL=(*AR,'O')
CURVES=tuple(a+str(t) for t in C['stages'] for a in ALL)
MATCH=('HM','UM','OM','ZM')
POL=('B','S','Z',*CURVES,*MATCH,*('retained_'+a for a in AR))

class Fit:
    def __init__(self,n,r):
        self.A=np.eye(n)*r
        self.b=np.zeros(n)
    def coef(self):
        return np.linalg.solve(self.A,self.b)
    def inv(self):
        return np.linalg.inv(self.A)
    def add(self,x,y,w=None):
        if len(x):
            h=x if w is None else w[:,None]*x
            self.A+=x.T@h
            self.b+=h.T@y

def independent_book(row,bl):
    a=bl['arrival']
    js,select=positions(row,bl)
    n=len(js)
    phi=np.frombuffer(base64.b64decode(row['phi']),dtype='<f4').reshape(n,69).astype('d')
    qq=np.asarray(row['q0'],dtype='d').reshape(n,3)
    qs=np.asarray(row['offer'],int)
    for j,w in enumerate(js):
        probs(qq[j])
        legal=[m for m in range(4) if m!=a['nominal'][w]]
        inc,chal=row['I'][j],row['C'][j]
        assert inc==preferred(row['safeI'][j],legal,row['reference'][j])
        assert chal==preferred(row['safeC'][j],legal,row['reference'][j])
        assert qs[j]==(chal if row['delta'][j]>0 else inc)
    assert np.all(phi[:,0]==1) and np.array_equal(phi[:,-4:],np.eye(4)[qs])
    return js,select,qs,phi,qq,qq[:,2]-qq[:,0]

def close_enough(a,b):
    np.testing.assert_allclose(a,b,rtol=2e-8,atol=3e-10)

def verify(i):
    response={a:Fit(69,C['action_ridge']) for a in ALL}
    meta={a:Fit(75,C['meta_ridge']) for a in AR}
    states={}
    phase=defaultdict(Counter)
    practice=Counter()
    instr={a:Counter() for a in AR}
    support=defaultdict(Counter)
    policies=defaultdict(Counter)
    bill={a:Counter() for a in ('B','ordinary',*AR)}
    val=Counter()
    examples={}
    exp_training={}
    bystage=[]
    seeds=set()
    origin=bl=kept=end=None
    def seal(row):
        js,select,offer,x,q,m0=independent_book(row,bl)
        co=np.array([bl['arrival']['cohort'][z] for z in js],int)
        g=np.array([bl['goal'][bl['index'][r]] for r in row['ids']],int)
        bl.update(book=row,sel=select,offer=offer,x=x,q=q,m0=m0,co=co,g=g)
        if bl['ph']=='practice':
            assert set(row['margins'])==set(ALL)
            marg={a:m0+x@h.coef() for a,h in response.items()}
            psi={}
            for a in ALL:
                close_enough(row['margins'][a],marg[a])
                if a in AR:
                    lev=np.sqrt(np.maximum((x*(x@response[a].inv())).sum(1),0.))
                    psi[a]=np.column_stack((x,q[:,2],q[:,0],marg[a],marg[a]-m0,lev,lev*marg[a]))
            close_enough(psi['L']@meta['L'].coef(),row['rank'])
            bl['psi']=psi
            ids=row['probes']
            reserved=set(ids)
            assert len(reserved)==len(ids)==(len(js)+2)//3 and reserved<=set(range(len(js)))
            rows=row['plan']
            seen,chosen=set(),set()
            for one in rows:
                members=one['group']
                assert 0<len(members)<=C['group'] and len(set(members))==len(members)
                assert not seen.intersection(members) and len({(co[j],g[j]) for j in members})==1
                seen.update(members)
                unif=one['uniform']
                assert unif in members
                for a,v in [('L',row['rank']),('H',row['margins']['H'])]:
                    fav=max(members,key=v.__getitem__)
                    take=unif if one['explore'] else fav
                    assert one['favorite'][a]==fav and one['take'][a]==take
                    assert one['weight'][a]==(2./(len(members)+1) if take==fav else 2.)
                assert one['take']['U']==unif and one['weight']['U']==1.
                chosen.update(one['take'].values())
                practice.update(groups=1,choice_groups=int(len(members)>1),shared_uniform=int(one['explore']),
                    L_diff_U=int(one['take']['L']!=unif),L_diff_H=int(one['take']['L']!=one['take']['H']),
                    L_diff_cold=int(not one['explore'] and one['take']['L']!=members[0]),
                    unique_charges=len(set(one['take'].values())))
            eligible={j for j in range(len(js)) if j not in reserved and all(row['margins'][a][j]<=0 for a in AR)}
            assert seen==eligible
            practice.update(common_refusals=len(eligible),ordinary=len(ids),eligible=len(js))
            bl.update(reserved={row['ids'][j] for j in ids},chosen={row['ids'][j] for j in chosen})
        else:
            blind=bl['ph'].startswith('blind')
            ts=C['stages'] if blind else (LAST,)
            scores={'Z':m0}
            scores.update({a+str(t):m0+x@states[t,a] for t in ts for a in ALL})
            assert set(row['margins'])==set(scores)
            for a,v in scores.items():
                close_enough(v,row['margins'][a])
                assert (np.array(row['margins'][a])>0).tolist()==row['chosen'][a]
            assert set(row['chosen'])==set(scores)|(set(MATCH) if blind else set())
            if blind:
                perm=row['perm']
                assert sorted(perm)==list(range(len(js)))
                for c0 in (0,1):
                    for j0 in (1,2):
                        for initial in (False,True):
                            group=[j for j in perm if co[j]==c0 and g[j]==j0 and row['chosen']['Z'][j]==initial]
                            active=sum(row['chosen']['L'+str(LAST)][j] for j in group)
                            for a in MATCH:
                                ref='Z' if a=='ZM' else a[0]+str(LAST)
                                eligible=sorted(group,key=row['margins'][ref].__getitem__,reverse=True)[:active]
                                assert set(eligible)=={j for j in group if row['chosen'][a][j]}
            else:
                assert row['perm'] is None

    def complete_practice(learn):
        row,ps,raw=bl['book'],bl['probe_seal'],bl['paths']
        x,q,m0=bl['x'],bl['q'],bl['m0']
        probes=np.asarray(row['probes'],int)
        rows=row['plan']
        assert set(raw)==set(bl['arrival']['ids'])
        labels={}
        costs={}
        for r,f in raw.items():
            b=f[None]
            bill['B'].update(episodes=1,steps=len(b['tr']))
            if r in bl['chosen'] or r in bl['reserved']:
                j=bl['sel'][r]
                k=(1,row['offer'][j])
                assert set(f)=={None,k}
                h=f[k]
                labels[j]=effect(b['z'],h['z'],int(bl['g'][j]))
                costs[j]=len(h['tr'])
                if r in bl['reserved']:
                    bill['ordinary'].update(episodes=1,steps=costs[j])
            else:
                assert set(f)=={None}
        y=np.array([labels[j] for j in probes],int)
        for a in AR:
            selected=np.asarray([r['take'][a] for r in rows],int)
            lab=np.array([labels[j] for j in selected],int)
            cost=sum(costs[j] for j in selected)
            if len(selected):
                bill[a].update(episodes=len(selected),steps=cost)
            tr=np.asarray(ps['decisions'][a],int).reshape(len(rows)+1,len(probes))
            cov=response[a].inv()
            b=response[a].coef()
            assert np.array_equal(tr[0],m0[probes]+x[probes]@b>0)
            for order,(j,l) in enumerate(zip(selected,lab)):
                v=cov@x[j]
                h=v/(1+x[j]@v)
                b+=h*(l-m0[j]-x[j]@b)
                cov-=np.outer(h,v)
                assert np.array_equal(tr[order+1],m0[probes]+x[probes]@b>0)
            flip=tr[1:]-tr[:-1]
            raw_credit=flip@y
            assert raw_credit.tolist()==learn['credit'][a]
            total=int((tr[-1]-tr[0])@y)
            assert sum(raw_credit)==total
            payouts=100.*raw_credit/max(len(probes),1)
            weight=np.array([one['weight'][a] for one in rows])
            z=instr[a]
            changed=np.any(flip!=0,axis=1)
            consequential=np.any((flip*y[None,:])!=0,axis=1)
            z.update(purchases=len(rows),pos=int((raw_credit>0).sum()),neg=int((raw_credit<0).sum()),
                flat=int((raw_credit==0).sum()),raw_gain=total,
                any_flip=int(changed.sum()),no_probe_flip=int((~changed).sum()),
                neutral_probes_only=int((changed&~consequential).sum()),
                cancelling_gains_losses=int((consequential&(raw_credit==0)).sum()),
                all_flips=int(np.abs(flip).sum()),
                endpoint_flips=int(np.count_nonzero(tr[-1]-tr[0])),probe_n=len(y),
                base_rescue=int(tr[0]@(y==1)),base_harm=int(tr[0]@(y==-1)),
                after_rescue=int(tr[-1]@(y==1)),after_harm=int(tr[-1]@(y==-1)),
                opened_safe=int(((tr[0]==0)&(tr[-1]==1)&(y==1)).sum()),opened_harm=int(((tr[0]==0)&(tr[-1]==1)&(y==-1)).sum()),
                avoided_harm=int(((tr[0]==1)&(tr[-1]==0)&(y==-1)).sum()),lost_safe=int(((tr[0]==1)&(tr[-1]==0)&(y==1)).sum()))
            for n,(j,l,h) in enumerate(zip(selected,lab,raw_credit)):
                labname={-1:'harm',0:'neutral',1:'rescue'}[int(l)]
                cr='pos' if h>0 else 'neg' if h<0 else 'flat'
                z['own_'+labname]+=1
                z[labname+'_credit_'+cr]+=1
                if a=='L':
                    one=rows[n]
                    if one['explore'] and len(one['group'])==4:
                        pre='uniform_top_' if one['favorite']['L']==j else 'uniform_other_'
                        z[pre+'n']+=1
                        z[pre+'credit_per100_sum']+=float(payouts[n])
                        z[pre+cr]+=1
                    if h and (labname,cr) not in exp_training:
                        changed=np.flatnonzero((flip[n]!=0)&(y!=0))
                        # The example is one of the actual later consequences, not a unique cause.
                        k=next((k for k in changed if int(flip[n,k]*y[k])*int(h)>0),changed[0])
                        root_p,root_z=row['ids'][j],ps['ids'][k]
                        move_p,move_z=int(row['offer'][j]),int(row['offer'][probes[k]])
                        exp_training[labname,cr]=dict(source=i,count=learn['count'],purchased=row['ids'][j],
                          actual=int(l),order=n,raw_credit=int(h),probe=ps['ids'][k],probe_result=int(y[k]),
                          before=int(tr[n,k]),after=int(tr[n+1,k]),move=move_p,goal=int(bl['g'][j]),
                          B=raw[root_p][None]['z'],Y=raw[root_p][1,move_p]['z'],
                          probe_move=move_z,probe_goal=int(bl['g'][probes[k]]),
                          probe_B=raw[root_z][None]['z'],probe_Y=raw[root_z][1,move_z]['z'])
            if len(probes):
                meta[a].add(bl['psi'][a][selected],payouts,weight)
            response[a].add(x[selected],lab-m0[selected])
        for m in response.values():
            m.add(x[probes],y-m0[probes])
        assert bill==learn['bill']
        assert learn['count']==phase['practice']['open']
        if learn['count'] in C['stages']:
            t=learn['count']
            with np.load(R/f'{i}_{t}.npz',allow_pickle=False) as d:
                for pref,models in [('action',response),('meta',meta)]:
                    for a,m in models.items():
                        close_enough(d[pref+a],m.coef())
                        close_enough(d[pref+a+'_inverse'],m.inv())
                        if pref=='action':states[t,a]=d[pref+a].copy()
            bystage.append(dict(t=t,stats={k:dict(z) for k,z in instr.items()},practice=dict(practice)))

    def close_eval():
        nonlocal bl
        if bl is None:
            return
        assert bl['ph']!='practice'
        ph,ar,book=bl['ph'],bl['arrival'],bl['book']
        assert set(bl['paths'])==set(ar['ids'])
        for qi,r in enumerate(ar['ids']):
            j=bl['index'][r]
            t,g=bl['slot'][j],bl['goal'][j]
            site=bl['sel'].get(r)
            f=bl['paths'][r]
            base=f[None]
            S=None if t<0 else play(t,bl['planned'][j] if t==0 else ar['planned'][qi])
            assert site is None or S is None
            req=None if site is None else (1,book['offer'][site])
            plays={a:req if site is not None and v[site] else S for a,v in book['chosen'].items()}
            plays.update(B=None,S=S)
            eval_only=ph.startswith('blind') and req is not None and req not in plays.values()
            assert set(f)==set(plays.values())|({req} if ph.startswith('blind') and req else set())
            def u(k):return effect(base['z'],f[k]['z'],g)
            if ph.startswith('validation'):
                for k in ('Z',*(a+str(LAST) for a in AR)):
                    val[k]+=u(plays[k])
                continue
            tier=ph.split('_')[-1]
            for a in AR:
                plays['retained_'+a]=plays[kept[a]]
            Z=plays['Z']
            if site is not None:
                old=book['chosen']['Z'][site]
                y=u(req)
                support[tier].update(n=1,old_take=int(old),old_no=int(not old),
                    old_refused_safe=int(not old and y==1),old_refused_harm=int(not old and y==-1),
                    old_accepted_safe=int(old and y==1),old_accepted_harm=int(old and y==-1),
                    can_save=int(y==1),can_harm=int(y==-1),extra=int(eval_only),
                    extra_steps=len(f[req]['tr']) if eval_only else 0)
            for a,k in plays.items():
                y0=u(k)
                obj=f[k]['z']
                st=policies[tier+'/'+a]
                st.update(n=1,sends=int(k is not None),true_path=int(physical(base,f[k])),vsS=y0-u(S),
                    both=int(obj==3),timely=int(bool(obj&1)),intact=int(bool(obj&2)),
                    new=int(site is not None and k is not None),rescued=int(site is not None and y0==1),
                    harmed=int(site is not None and y0==-1))
                if site is not None:
                    sent=k is not None
                    st.update(reopened=int(not old and sent),new_safe=int(not old and sent and y==1),
                        new_harm=int(not old and sent and y==-1),closed=int(old and not sent),
                        lost_safe=int(old and not sent and y==1),avoided_harm=int(old and not sent and y==-1),
                        delta=y0-u(Z))
            if site is not None:
                m='L'+str(LAST)
                send=plays[m] is not None
                if send!=old and y:
                    label=('added_safe' if y==1 else 'added_harm') if send else ('lost_safe' if y==1 else 'avoided_harm')
                    if label not in examples:
                        examples[label]=dict(i=i,r=r,tier=tier,g=g,move=req[1],B=base['z'],alternative=f[req]['z'],
                            initial=bl['m0'][site],latest=book['margins'][m][site],U=book['margins']['U'+str(LAST)][site])
        bl=None

    with gzip.open(R/f'{i}.jsonl.gz','rt',encoding='utf8') as f:
        for line in f:
            row=json.loads(line)
            ev=row['ev']
            if ev=='origin':
                assert origin is None and row['i']==i
                origin=row
            elif ev=='open':
                close_eval()
                ph,rs=row['ph'],row['ids']
                assert not ph.startswith('blind') or kept is not None
                assert not row['panel'] and len(set(rs))==len(rs) and not seeds.intersection(rs)
                seeds.update(rs)
                want=[r for j,r in enumerate(rs) if ph!='practice' or row['slot'][j]==1 or (row['slot'][j]==0 and row['planned'][j]<0)]
                bl=dict(row,index={r:j for j,r in enumerate(rs)},wanted=want,paths=defaultdict(dict))
                phase[ph]['open']+=len(rs)
            elif ev=='arrive':
                assert row['ph']==bl['ph'] and row['ids']==bl['wanted'] and not bl['paths']
                bl.update(arrival=row,reached={r:j for j,r in enumerate(row['ids'])})
                for q,r in enumerate(row['ids']):
                    j=bl['index'][r];t=bl['slot'][j]
                    assert bl['goal'][j] in (1,2) and row['nominal'][q]==row['obs'][q][1]
                    assert row['cohort'][q]==(0 if t==0 and bl['planned'][j]<0 else 1 if t==1 and row['planned'][q]<0 else -1)
                phase[row['ph']]['reached']+=len(row['ids'])
                phase[row['ph']]['eligible']+=sum(c>=0 for c in row['cohort'])
            elif ev in ('practice_seal','seal'):
                assert row['ph']==bl['ph'] and ev==('practice_seal' if bl['ph']=='practice' else 'seal') and not bl['paths']
                seal(row)
            elif ev=='path':
                ph,r=row['ph'],row['r']
                assert ph==bl['ph'] and 'book' in bl
                if ph=='practice':
                    assert (r in bl['reserved'])==('probe_seal' in bl)
                v=bl['paths'][r]
                k=check_path(row,bl['op'][bl['index'][r]],bl['arrival']['obs'][bl['reached'][r]],v)
                assert k not in v and (k is None)==(not v)
                v[k]=row
                phase[ph].update(episodes=1,steps=len(row['tr']))
            elif ev=='probe_seal':
                assert bl['ph']=='practice' and 'probe_seal' not in bl
                assert set(bl['paths'])==set(bl['reached'])-bl['reserved']
                assert all(len(bl['paths'][r])==2 for r in bl['chosen'])
                assert row['ids']==[bl['book']['ids'][j] for j in bl['book']['probes']]
                bl['probe_seal']=row
            elif ev=='learn':
                assert 'probe_seal' in bl
                complete_practice(row)
                bl=None
            elif ev=='keep':
                close_eval()
                kept={a:(a+str(LAST) if val[a+str(LAST)]>val['Z'] else 'Z') for a in AR}
                assert kept==row['keep'] and val==row['values']
            elif ev=='end':
                close_eval()
                end=row
            else:raise ValueError(ev)
    assert end['cost']=={k:sum(ph[k] for ph in phase.values()) for k in ('episodes','steps')}
    assert end['bill']==bill and end['keep']==kept and bilook(bill)==(practice['groups'],)*3
    assert bill['ordinary']['episodes']==practice['ordinary'] and bill['B']['episodes']==phase['practice']['reached']
    assert phase['practice']['episodes']==bill['B']['episodes']+practice['ordinary']+practice['unique_charges']
    assert phase['practice']['open']==LAST and [x['t'] for x in bystage]==C['stages']
    for ph,(_,n) in C['banks'].items():
        if not ph.startswith('practice'):
            assert phase[ph]['open']==phase[ph]['reached']==n*len(C['zones'])
    return dict(i=i,world=origin['world'],phases=phase,bill=bill,practice=practice,credit=instr,stages=bystage,
        validation=val,retained=kept,support=support,policies=policies,examples=examples,
        learning_examples={a+'_'+b:k for (a,b),k in exp_training.items()},cost=end['cost'])

def bilook(b):
    return tuple(b[a]['episodes'] for a in AR)

def main():
    n=read(R/'exit.json')
    assert n['complete'] and n['done']==C['sources']
    for rel,h in read(R/'start.json')['pins'].items():
        assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==h
    with ProcessPoolExecutor(max_workers=C['workers']) as pool:
        rows=list(pool.map(verify,C['sources']))
    assert n['cost']==sum((Counter(r['cost']) for r in rows),Counter())
    totals={}
    for field in ('phases','bill','credit','support','policies'):
        tot=totals[field]=defaultdict(Counter)
        for row in rows:
            for k,v in row[field].items():
                tot[k].update(v)
    totals['practice']=sum((Counter(r['practice']) for r in rows),Counter())
    totals['support']['combined']=Counter()
    for tier in ('near','tight'):
        totals['support']['combined'].update(totals['support'][tier])
    pol=totals['policies']
    for a in POL:
        p0=pol['combined/'+a]
        for tier in ('near','tight'):
            p0.update(pol[tier+'/'+a])
        if a!='B':
            assert p0['vsS']==p0['rescued']-p0['harmed']
            assert p0['delta']==p0['new_safe']+p0['avoided_harm']-p0['new_harm']-p0['lost_safe']
    cols=('n','new','rescued','harmed','vsS','reopened','new_safe','new_harm','closed','lost_safe','avoided_harm','delta','both','timely','intact')
    with (E/'comparison.csv').open('x',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f);w.writerow(('tier','arm',*cols))
        for tier in ('near','tight','combined'):
            for a in POL:
                w.writerow((tier,a,*(pol[tier+'/'+a][k] for k in cols)))
    with (E/'results.json').open('x',encoding='utf8') as f:
        json.dump(dict(native=n,pooled=totals,sources=rows),f,indent=2,ensure_ascii=False,allow_nan=False)
    with (E/'feedback_examples.csv').open('x',newline='',encoding='utf-8-sig') as f:
        cols=('source','count','purchased','goal','move','B','Y','actual','order','raw_credit',
              'probe','probe_goal','probe_move','probe_B','probe_Y','probe_result','before','after')
        w=csv.DictWriter(f,fieldnames=cols);w.writeheader()
        for row in rows:w.writerows(row['learning_examples'].values())
    print('Verified',n['cost'],'paid checks per arm',totals['practice']['groups'],'ordinary',totals['practice']['ordinary'])

if __name__=='__main__':main()
