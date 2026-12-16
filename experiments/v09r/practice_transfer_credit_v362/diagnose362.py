"""Native receiver receipts and independent repeatability of the counterfactual lesson."""
from base362 import *
from analyze361b import independent_book,desc,check_path,effect,near
from rfl_practice_transfer_credit_v362 import append_history,empty_history
from collections import defaultdict
from scipy.stats import rankdata

def corr(a,b,spearman=False):
    a=np.asarray(a,float);b=np.asarray(b,float)
    if not len(a) or np.ptp(a)==0 or np.ptp(b)==0:return None
    if spearman:a=rankdata(a);b=rankdata(b)
    return float(np.corrcoef(a,b)[0,1])

def receipt(i):
    setup_cpu();seen=set();counts=defaultdict(Counter);banks={}
    for tag in ('teachA','checkB'):
        with np.load(RE/f'{i}_{tag}.npz') as f:banks[tag]={k:f[k] for k in f}
    pos=Counter();bl=None
    def close(bl):
        if bl:assert len(bl['finished'])==len(bl['want']) and set(bl['finished'])==set(bl['want'])
    with gzip.open(RE/f'{i}.jsonl.gz','rt',encoding='utf8') as f:
        for ln in f:
            row=json.loads(ln);e=row['ev']
            if e=='origin':assert row['i']==i and row['seed']==C['receiver_seed']+i
            elif e=='open':
                close(bl);ph=row['ph'];ids=row['ids'];assert len(ids)==len(set(ids))==C['receiver_chunk'] and not seen.intersection(ids)
                seen.update(ids);bl=dict(row,index={r:j for j,r in enumerate(ids)},paths=defaultdict(dict),finished=[])
                counts[ph].update(scheduled=len(ids))
            elif e=='arrive':
                bl['arrival']=row
                assert row['ids']==[r for j,r in enumerate(bl['ids']) if bl['slot'][j]==1 or (bl['slot'][j]==0 and bl['planned'][j]<0)]
                bl['arridx']={r:j for j,r in enumerate(row['ids'])}
            elif e=='receiver_seal':
                js,sel,a,x,q,m=independent_book(row,bl);ri=row['ids'];off=pos[ph];sl=slice(off,off+len(ri));D=banks[ph]
                assert ri==D['root'][sl].tolist()
                co=[bl['arrival']['cohort'][j] for j in js];g=[bl['goal'][bl['index'][r]] for r in ri]
                lev=np.sqrt((x*x).sum(1)/3.);d=desc(row,bl,js,q,m,lev)
                for key,arr in [('phi',x),('desc',d),('q',q),('goal',g),('co',co),('offer',a)]:near(D[key][sl],arr)
                bl.update(want=ri,idx=sel,off=off,offer=a);pos[ph]+=len(ri);counts[ph]['screen_only']+=len(bl['arrival']['ids'])-len(ri)
            elif e=='path':
                r=row['r'];j=bl['idx'][r];ps=bl['paths'][r];rr=check_path(row,bl['op'][bl['index'][r]],bl['arrival']['obs'][bl['arridx'][r]],ps)
                assert rr not in ps and (rr is None)==(not ps);ps[rr]=row
                counts[ph].update(episodes=1,path_steps=len(row['tr']))
                if rr is not None:
                    z=bl['off']+j;D=banks[ph];bg=ps[None]
                    assert rr==(1,bl['offer'][j]) and (bg['z'],row['z'])==(D['z0'][z],D['z1'][z])
                    assert D['u'][z]==effect(bg['z'],row['z'],D['goal'][z]) and D['steps'][z]==len(bg['tr'])+len(row['tr'])
                    bl['finished'].append(r);counts[ph]['pairs']+=1
            else:raise ValueError(e)
    close(bl);assert dict(counts)==read(RE/f'{i}.json')
    assert not set(banks['teachA']['root'])&set(banks['checkB']['root'])
    return counts,banks

def verify(i):
    cost,rec=receipt(i);banks=('teachA','checkB')
    with np.load(TE/f'{i}_paid.npz') as f:H={k:f[k] for k in f}
    raw={}
    for k in banks:
        with np.load(TE/f'{i}_{k}_credits.npz') as f:raw[k]=f['n_changed_better_worse_net']
    logmeta=read(TE/f'{i}.json');official={(v['bank'],v['bout'],v['wave']):v for v in logmeta['joint']}
    joint={k:Counter() for k in banks}
    assert len(H['root'])==len(np.unique(H['root']))==logmeta['paid'] and not set(H['root'])&set(rec['teachA']['root']) and not set(H['root'])&set(rec['checkB']['root'])
    for bout in range(len(C['origins'])):
        with np.load(prev361.R/f'{i}_{bout}_responses.npz') as f:ww=f['U']
        rr={}
        for k in banks:
            with np.load(TE/f'{i}_{bout}_{k}_readout.npz') as f:rr[k]={x:f[x] for x in f}
            d=rr[k];z=np.searchsorted(np.sort(rec[k]['root']),d['rid']);order=np.argsort(rec[k]['root'])[z]
            assert np.array_equal(rec[k]['root'][order],d['rid']) and len(set(d['rid']))==len(z)
            assert np.array_equal(d['y'],(1-2*d['orig'].astype(int))*rec[k]['u'][order])
        past=empty_history()
        for w in range(C['waves']):
            ix=np.flatnonzero((H['bout']==bout)&(H['wave']==w))
            h=H['h'][ix];base=H['base'][ix];y=H['classes'][ix];single=[]
            for n,v in enumerate(y):
                before=append_history(past,h[n:n+1],base[n:n+1],y[n:n+1]);aw,_=adapt(*before,C['online_ridge']);single.append(aw)
            after=append_history(past,h,base,y);wa,_=adapt(*after,C['online_ridge']);near(wa,ww[w+1])
            for k in banks:
                d=rr[k];hh=d['h'];y0=d['y'];margin=d['base'];v=np.array([-1.,0.,1.])
                old=(margin+hh@(ww[w]@v)>0.).astype('i2')
                nxt=(margin[:,None]+hh@np.stack([aw@v for aw in [*single,wa]],axis=1)>0.).astype('i2')
                change=nxt-old[:,None];val=change*y0[:,None]
                rebuilt=np.column_stack((np.full(len(single)+1,len(y0)),(change!=0).sum(0),(val==1).sum(0),(val==-1).sum(0),val.sum(0)))
                assert np.array_equal(rebuilt[:-1],raw[k][ix])
                o=official[k,bout,w];tot=int(rebuilt[:-1,-1].sum());actual=int(rebuilt[-1,-1])
                assert (o['sum_single'],o['joint'],o['joint_changed'])==(tot,actual,int(rebuilt[-1,1]))
                joint[k].update(waves=1,unequal=int(tot!=actual),opposite_sign=int(tot*actual<0),abs_gap=abs(tot-actual),sum_of_singles=tot,actual_batch=actual)
            past=after
    ab=np.column_stack([100.*raw[k][:,-1]/raw[k][:,0] for k in banks])
    with np.load(EV/f'{i}_meta.npz') as m:pred=(H['features']-m['mean'])/m['scale']@m['W']+m['bias']
    vals=np.column_stack((ab,pred,H['local']));g=6*H['bout']+H['wave']
    return dict(i=i,cost=cost,joint=joint,vals=vals,g=g,
                runtime={k:dict(n=len(raw[k]),unchanged_decisions=int((raw[k][:,1]==0).sum()),positive=int((raw[k][:,-1]>0).sum()),negative=int((raw[k][:,-1]<0).sum()),
                               zero=int((raw[k][:,-1]==0).sum())) for k in banks})

def stats(zz):
    a,b,k,t,loc=zz.T;both=(a*b!=0)
    return dict(n=len(a),A_positive=int((a>0).sum()),A_negative=int((a<0).sum()),A_zero=int((a==0).sum()),
        B_positive=int((b>0).sum()),B_negative=int((b<0).sum()),B_zero=int((b==0).sum()),
        nonzero_on_both=int(both.sum()),same_sign_nonzero=int((a*b>0).sum()),opp_sign=int((a*b<0).sum()),
        nonzero_A_zero_B=int(((a!=0)&(b==0)).sum()),A_to_B_spearman=corr(a,b,True),A_to_B_pearson=corr(a,b),
        held_T_to_B_spearman=corr(t,b,True),held_K_to_B_spearman=corr(k,b,True),
        held_T_to_A_spearman=corr(t,a,True),held_K_to_local_spearman=corr(k,loc,True),local_to_B_spearman=corr(loc,b,True))
def main():
    assert read(TE/'exit.json')['complete'] and all((EV/f'{i}_meta.npz').exists() for i in C['sources'])
    with ProcessPoolExecutor(max_workers=3) as pool:rows=list(pool.map(verify,C['sources']))
    zd=[];within=[];ts=defaultdict(Counter);jc=defaultdict(Counter);rs=defaultdict(Counter)
    for row in rows:
        z=row.pop('vals');group=row.pop('g');zd.append(z);center=z.copy()
        for g in np.unique(group):center[group==g]-=z[group==g].mean(0)
        within.append(center);row['stats']=stats(z)
        for k,v in row['cost'].items():ts[k].update(v)
        for k,v in row['joint'].items():jc[k].update(v)
        for k,v in row['runtime'].items():rs[k].update(v)
    wc=np.concatenate(within);h=stats(np.concatenate(zd))
    h.update(within_wave_centered_A_B_pearson=corr(wc[:,0],wc[:,1]),within_wave_centered_T_B_pearson=corr(wc[:,3],wc[:,1]),within_wave_centered_K_B_pearson=corr(wc[:,2],wc[:,1]))
    o=dict(description='Independent reads of actual receiver trajectories; full 5332 single additions and 384 whole batches reconstructed. No receiver is counted again as new environment practice.',per_bank_cost=ts,
        joint_nonadditivity=jc,credits=rs,reliability=h,by_source=rows)
    with (E/'teaching_diagnostics.json').open('x',encoding='utf8') as f:json.dump(o,f,indent=2,allow_nan=False)
    print('verified receivers and marginal lessons',h,flush=True)
if __name__=='__main__':main()
