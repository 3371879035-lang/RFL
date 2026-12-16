"""Only this module scores committed actions on unopened pilot futures."""
import numpy as np
from world import read,dump,sha,value
from fit import sign
def pct(x):return float(np.mean(x))
def packed(d):return dict(n=len(d),positive=int((d>0).sum()),negative=int((d<0).sum()),sum=float(d.sum()),mean=pct(d))
def report(split):
    c,g,res=[split+'_'+t+'.json' for t in ('commit','grade','results')]
    C=read(c);G=read(g);ARMS=C['arms'];assert sha(c)==G['commit_sha']
    rows={};direction={a:[] for a in ('read','shuffled')};directions={};perm=[];mem=0
    for row,grade in zip(C['rows'],G['rows'],strict=True):
        root,enc=row['root'],row['enc'];assert (root,enc)==(grade['root'],grade['enc'])
        ent=row['entry'];out=row['out'];bits=np.array([s['bits'] for s in grade['tapes']])
        assert len(bits)==32
        V=(((bits&1)>0).astype(float)+((bits&2)>0))/2
        U=V.mean(0);diff=U[1]-U[0];winner=sign(diff);old=ent['old'];oa=0 if old==0 else 1
        fresh={};ex=row['rounds'][0]['actual'];pred=0 if ex is None else ent['pred'][ex['symbol']]
        for a,d in out.items():
            col={'candidate':1,'original':0,'fixed':2}[d['deploy']];dec=d['dec']
            fresh[a]=dict(deployment=d['deploy'],dec=dec,utility=U[col],delta_vs_original=U[col]-U[0],
                selected_winner=bool(winner!=1 and dec==winner) if a!='fixed' else None,
                withdrawn=d.get('withdrawn',False),gain_after_withdraw=U[col]-U[oa] if d.get('withdrawn') else 0,
                direction=bool(a in direction and pred!=0 and np.sign(dec-ent['pre'])==pred) if a!='fixed' else None)
        rows[root,enc]=dict(root=root,enc=enc,old=old,advantage=diff,winner=winner,pred=pred,
             predicted_direction_matches_future=bool(pred and winner!=1 and pred==np.sign(winner-ent['pre'])),utility=U.tolist(),arms=fresh)
        for a in direction:direction[a].append(int(fresh[a]['direction']))
        directions.setdefault(enc,[]).append(int(fresh['read']['direction'])-int(fresh['shuffled']['direction']))
        if enc=='1':mem+=int(row['memory_out'] is not None)
        for v in row['rounds']:
            if v['donor'] is not None:perm.append((tuple(v['donor'])==(root,enc),v['donor'][0]==root,v['stratum_size']))
    roots=sorted(set(k[0] for k in rows));N=len(roots)
    # One root is the sampling unit; primary I pools its three encounters equally.
    dif=np.array([[np.mean([int(rows[r,e]['arms']['read']['direction'])-int(rows[r,e]['arms']['shuffled']['direction']) for e in ('1','A','B')]),
        *[int(rows[r,'A']['arms']['read']['selected_winner'])-int(rows[r,'A']['arms'][a]['selected_winner']) for a in ('sealed','clear')],
        int(rows[r,'B']['arms']['read']['withdrawn'])-int(rows[r,'A']['arms']['read']['withdrawn'])] for r in roots])
    u=dif.mean(0);boot=np.random.default_rng(462).integers(N,size=(10000,N));bm=dif[boot].mean(1);bd=np.c_[bm[:,0],np.minimum(bm[:,1],bm[:,2]),bm[:,3]]
    ds=[u[0],min(u[1],u[2]),u[3]]
    wd=[rows[r,'B']['arms']['read']['gain_after_withdraw'] for r in roots if rows[r,'B']['arms']['read']['withdrawn']]
    improve=pct(wd) if wd else None
    passes=[ds[0]>=.1,ds[1]>=.1,ds[2]>=.1 and improve is not None and improve>0]
    # Descriptive paired calibration of the mechanism, never a pilot eligibility filter.
    def prop(stage,arm,key):return pct([rows[r,stage]['arms'][arm][key] for r in roots])
    summary={e:{a:{'mean_deployed_utility':prop(e,a,'utility'),'mean_delta_vs_original':prop(e,a,'delta_vs_original'),
                    'withdrawals':sum(rows[r,e]['arms'][a]['withdrawn'] for r in roots),
                    'selected_strict_winner':sum(rows[r,e]['arms'][a]['selected_winner'] for r in roots) if a!='fixed' else None,
                    'suspensions':sum(rows[r,e]['arms'][a]['dec']==1 for r in roots)} for a in ARMS} for e in ('1','A','B')}
    rounds=[v for r in C['rows'] for v in r['rounds']]
    cost={a:sum(v['clear_reserved_steps'] if a=='clear' else 0 if a=='fixed' else v['common_reserved_steps'] for v in rounds) for a in ARMS}
    counts=dict(admitted=N,encounters=len(rows),memories=mem,abstain_or_no_memory=N-mem,
                common_first=sum(r['rounds'][0]['common'] is not None for r in C['rows']),followup_union=sum(r['rounds'][1]['common'] is not None for r in C['rows']),
                genuine_followups=sum(len(r['out']['read']['seen'])==2 for r in C['rows']),
                shuffled_permuted=len(perm),donor_self=sum(v[0] for v in perm),donor_same_root=sum(v[1] for v in perm),
                predicted_nonzero=sum(v['pred']!=0 for v in rows.values()))
    dump(res,dict(commit_sha=sha(c),grade_sha=sha(g),counts=counts,primary=ds,paired_descriptive_95=np.quantile(bd,[.025,.975],axis=0).T,
        gate_pass=passes,advance=False,b_withdraw_gain=improve,b_withdraw_gain_n=len(wd),b_withdraw_gain_all_root=sum(wd)/N,
        direction_hits={a:sum(z) for a,z in direction.items()},direction_delta_by_stage={e:pct(x) for e,x in directions.items()},
        second_two_contrasts=u[1:3],summary=summary,cost_reserved_steps=cost,root_differences=dif,by_encounter=list(rows.values())))

