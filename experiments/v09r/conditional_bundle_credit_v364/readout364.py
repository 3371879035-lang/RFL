"""Descriptive diagnostics and user tables. Blind equivalence ranges are never used for choice."""
from analyze364 import *
from scipy.stats import rankdata
def auc(z,y):
    ii=y!=0;a=np.asarray(z)[ii];v=np.asarray(y)[ii]>0;p=int(v.sum());n=len(v)-p
    return float((rankdata(a)[v].sum()-p*(p+1)/2)/(p*n)) if p and n else None
def main():
    data=read(E/'results.json');v=data['pooled'];pol=v['policy'];rows=[]
    for fam in I:
        for k in ('G','J','R','A','F','S','F1','E1','E','G3','F3','Req','Aeq','Seq','randomeq'):
            z=pol['blind/all/Z'];g=pol['blind/all/'+fam+'G'];val=pol['blind/all/'+fam+k]
            rows.append([fam,k,val['tasks'],val['flip'],val['better'],val['worse'],val['net'],val['net']-g['net'],*[val[m]-z[m] for m in ('both','timely','intact')]])
    def csvout(name,names,rows):
        with (E/name).open('x',encoding='utf-8-sig',newline='') as f:
            w=csv.writer(f);w.writerow(names);w.writerows(rows)
    csvout('whole.csv',['history','policy','blind_tasks','changed_from_Z','better_vs_Z','worse_vs_Z','net_vs_Z','net_vs_own_G','both_vs_Z','timely_vs_Z','intact_vs_Z'],rows)
    stats={};ties={k:Counter() for k in I};tie_examples={};eqrows=[];scrows=[]
    for k in I:
        rr=[rd(REP/f'{i}_{k}_prospective_scores.npz') for i in C['sources']];y=np.concatenate([v0['target'] for v0 in rr])
        stats[k]={}
        for m0 in ('R','A','F','S'):
            qs=np.concatenate([p0[m0] for p0 in rr]);sel=qs>0;obs=y[sel]
            vals=dict(rows=len(y),nonneutral=int((y!=0).sum()),auc_nonzero=auc(qs,y),mean_pred=float(qs.mean()),mean_observed=float(y.mean()),
                signed_MSE=float(np.mean((qs-y)**2)),switches=int(sel.sum()),avg_switched_true=float(obs.mean()) if len(obs) else None,
                source_aucs=[auc(z[m0],z['target']) for z in rr])
            scrows.append([k,m0,*[vals[n] for n in ('rows','nonneutral','auc_nonzero','mean_pred','mean_observed','signed_MSE','switches','avg_switched_true')]])
            stats[k][m0]=vals
        for row in data['by_source']:
            i=row['i']
            for bout in row['bouts']:
                b=bout['b'];H=rd(HIST/f'{i}_{b}_{k}_6.npz');N=len(H['kind'])
                def opts(ph):
                    S=rd(EV/f'{i}_{b}_{ph}_sealed.npz');act=np.unpackbits(S[k],axis=1,bitorder='little')[:,:N].astype(bool)
                    g=S['ok']&((S['l']@V+S['h']@(H['W']@V))>0)
                    return np.column_stack((g,act))
                t,held=opts('try'),opts('blind')
                key=bout['selection']['fixed'][k+'E']+1
                equiv=np.flatnonzero(np.all(t==t[:,key,None],axis=0))
                truth=rd(REP/f'{i}_{b}_actual.npz')['y'];diff=(held.astype(int).T@truth)-int(held[:,0]@truth)
                unique_try=len(set(np.packbits(t,axis=0).T.copy()[j].tobytes() for j in range(N+1)))
                spread=int(diff[equiv].max()-diff[equiv].min());nbeh=len(set(x.tobytes() for x in np.packbits(held[:,equiv],axis=0).T.copy()))
                ct=ties[k];ct.update(bouts=1,candidates_including_full=N+1,unique_try_actions=unique_try,selected_has_exact_try_twins=int(len(equiv)>1),
                    exact_twins_split_blind_actions=int(nbeh>1),exact_twins_split_blind_utility=int(spread>0),sum_num_equivalent_to_selected=len(equiv))
                eqrows.append([i,b,k,N+1,unique_try,key-1,len(equiv),nbeh,int(diff[key]),int(diff[equiv].min()),int(diff[equiv].max())])
                if spread and k not in tie_examples:tie_examples[k]=dict(source=i,bout=b,count=len(equiv),blind_gain=int(diff[key]),min_blind=int(diff[equiv].min()),max_blind=int(diff[equiv].max()))
    csvout('prospective.csv',['history','information','reachable','true_nonneutral','auc_on_nonneutral','mean_prediction','actual_mean','mean_square_error','proposed_changes','actual_mean_for_proposed_changes'],scrows)
    csvout('equivalent_on_try.csv',['lineage','bout','history','catalogue_size_with_full','distinct_action_maps_on_try','selected_minus_index','count_equal_to_selected_on_try','distinct_maps_of_these_on_blind','selected_blind_gain_vs_full','min_in_this_set','max_in_this_set'],eqrows)
    csvout('lineages.csv',['lineage','policy','blind_net_vs_Z'],[[r['i'],arm,sum(b['blind'][arm] for b in r['bouts'])] for r in data['by_source'] for arm in ('Z','O','UG','UJ','UR','UA','UF','US','UE','TG','TJ','TR','TA','TF','TS','TE','keep')])
    fit=[read(FIT/f'{i}.json') for i in C['sources']];m=[read(D/f'{i}.json') for i in C['sources']]
    save(E/'diagnostics.json',dict(prospective=stats,try_equivalence=ties,examples=tie_examples,train_unique_receiver_roots=sum(z['unique_receivers'] for z in m),
        train_rows_by_fold=[z['rows'] for z in fit],updates_per_net_by_fold=[z['updates_per_net'] for z in fit],parameter_count=fit[0]['parameters']))
    print('diagnostics & tables complete',ties)
if __name__=='__main__':main()
