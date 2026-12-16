"""Summarize matched-input interventions and covered native counterfactuals. No outcome imputation."""
from pathlib import Path
from collections import Counter
import gzip,json, numpy as np
P=Path(__file__).resolve().parent
R=[json.loads(l) for l in gzip.open(P/'blind_decisions.jsonl.gz','rt',encoding='utf8')]
def stat(v):
    a=np.asarray(v,'f8')
    return None if not len(a) else {'mean':float(a.mean()),'quartiles':np.quantile(a,[.25,.5,.75]).tolist(),'p90':float(np.quantile(a,.9)),'max':float(a.max())}
def ci(rows,v):
    v=np.asarray(v,'f8');rt=np.array([r['root'] for r in rows]);u,i,c=np.unique(rt,return_inverse=True,return_counts=True)
    if len(c)==0:return None
    by=np.bincount(i,weights=v)/c;rr=np.random.default_rng(4501210+509);q=[]
    for j in range(0,3500,96):
        sel=rr.integers(0,len(c),size=(min(96,3500-j),len(c)));q.extend(by[sel].mean(1))
    return [float(by.mean()),*np.quantile(q,[.025,.975]).tolist()]
def ids(r):return {k:r[k] for k in ('root','shard','win','b','k','F')}
def gate_table(rows,base):
    out={}
    for r in rows:
        x=r[base];y=r['main'];key=('same_nom' if x['n']==y['n'] else 'diff_nom')
        if 'a' not in x:key+='/unknown_final'
        else:
            key+=('/same_final' if x['a']==y['a'] else '/diff_final')
            if x['a']==y['a']==r['F']:key+='/both_F'
        out[key]=out.get(key,0)+1
    return out
def costs(rows,base):
    count=len(rows);known=[r for r in rows if 'missing' not in r[base]]
    same=[r for r in known if r['main']['a']==r[base]['a']==r['F']]
    change=[r for r in known if r['main']['a']!=r[base]['a']]
    dj=[(r['main']['J']-r[base]['J'])*1000 for r in known];dc=[r['main']['b']-r[base]['b'] for r in known]
    d=len(known)
    return dict(total=count,covered=d,missing=dict(Counter(r[base]['missing'] for r in rows if 'missing' in r[base])),
        predicted_g_x1000=ci(known,[1000*r['dec'][int(base=='stop1')]['score'] for r in known]),
        realised_J_difference_x1000=ci(known,dj),
        fee_difference=ci(known,dc), raw_J_signs_pos_zero_neg=[sum(x>0 for x in dj),sum(x==0 for x in dj),sum(x<0 for x in dj)],
        with_same_F=len(same),both_F_and_spent_more=sum(r['main']['b']>r[base]['b'] for r in same),
        changed_final=len(change),later_signs_among_changed=[sum(r['main']['Y']>r[base]['Y'] for r in change),sum(r['main']['Y']==r[base]['Y'] for r in change),sum(r['main']['Y']<r[base]['Y'] for r in change)],
        stages=gate_table(rows,base))
def profile(dep):
    eligible=[r for r in R if len(r['dec'])>dep];picked=[r for r in eligible if r['dec'][dep]['pick']>=0]
    all_z=[r['dec'][dep] for r in eligible];z=[r['dec'][dep] for r in picked]
    out=dict(views=len(eligible),roots=len(set(r['root'] for r in eligible)),bought=len(z),expect_x1000_percase=stat([a['score']*1000 for a in z]),
        selected_gain_below_raw_levels={str(k):sum(a['score']<k for a in z) for k in (1e-8,1e-6,1e-4,1e-3)},
        best_probability_zero=stat([a['P'][1] for a in z]),selected_Pzero_ge_99pct=sum(a['P'][1]>=.99 for a in z),
        alternative_count=stat([a['legal'] for a in z]),num_est_positive=stat([a['positive'] for a in z]),
        median_question_nonpositive_but_top_bought=sum(a['median']<=0 for a in z),
        only_one_positive=sum(a['positive']==1 for a in z),ordinary_lead_nonpositive=sum(a['lead_score']<=0 for a in z),
        actual_chooses_lead=sum(a['lead']==a['best'] for a in z),
        nominee_changes_by_that_receipt_same_fee=sum(a['nom_if_seen']!=a['nom_if_masked'] for a in z),
        nonzero_sign_receipts=sum(a['receipt_d']!=0 for a in z),
        matched_high_precision_sign_disagreements=sum((a['double_pick']>=0)!=(a['pick']>=0) for a in all_z),
        matched_high_precision_action_disagreements=sum(a['double_pick']!=a['pick'] for a in all_z),
        half_precision_input_action_disagreements=sum(a['half_input_pick']!=a['pick'] for a in all_z),
        pre_tail_bought_in_these_states=sum(a['pre_tail_pick']>=0 for a in all_z),
        pre_tail_changed_buy_skip=sum((a['pre_tail_pick']>=0)!=(a['pick']>=0) for a in all_z),
        max_logged_score_error=max(a['score_error'] for a in all_z))
    if dep:
        for key in ('masked','terminal'):
            out[key+'_vs_full']=dict(full_buy_shadow_buy=sum(a['pick']>=0 and a[key]['pick']>=0 for a in all_z),
                full_buy_shadow_stop=sum(a['pick']>=0 and a[key]['pick']<0 for a in all_z),
                full_stop_shadow_buy=sum(a['pick']<0 and a[key]['pick']>=0 for a in all_z),
                full_stop_shadow_stop=sum(a['pick']<0 and a[key]['pick']<0 for a in all_z),
                different_choice_given_both_buy=sum(a['pick']>=0 and a[key]['pick']>=0 and a['pick']!=a[key]['pick'] for a in all_z))
        out['repeated_first_query']=sum(a['first_q']==a['pick'] for a in z)
        out['first_d_counts_given_second_buy']=dict(Counter(a['first_d'] for a in z))
        out['after_first_posterior_tv']=stat([a['posterior_tv'] for a in all_z])
    out['actual_complete_branch']=costs(picked,'stop1' if dep else 'direct')
    return out
def example():
    sel=[r for r in R if len(r['dec'])==2 and r['dec'][1]['pick']>=0]
    pool=[r for r in sel if 'missing' not in r['stop1'] and r['stop1']['a']==r['main']['a']==r['F'] and r['main']['b']>r['stop1']['b']]
    med=float(np.median([r['dec'][1]['score'] for r in sel]));r=min(pool,key=lambda r:abs(r['dec'][1]['score']-med))
    return dict(case=ids(r),why_selected='Illustration: unchanged incumbent, extra real steps; chosen closest to median of bought second-query forecasts.',first=r['dec'][0],second=r['dec'][1],after_stop1=r['stop1'],after_2=r['main'])
def main():
    assert len(R)==2295 and len({(r['win'],r['shard'],r['k'],r['root'],r['b']) for r in R})==len(R)
    out=dict(first=profile(0),second=profile(1),example=example(),interpretation='Forecast distributions correspond to training targets from 16 independent applications. Blind external estimates use 32; tiny positive expected values do not by themselves demonstrate an advantage. Realised means and 95% bootstrap intervals in actual_complete_branch are paired at root level, conditional on the reconstructable purchased subset; other raw counts and quantiles are by decision.')
    with (P/'findings.json').open('x',encoding='utf8') as f:json.dump(out,f,ensure_ascii=False,indent=2)
    print(json.dumps(out,ensure_ascii=False,indent=1))
if __name__=='__main__':main()
