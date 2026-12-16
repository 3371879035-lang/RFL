"""What did the selected, physically purchased experiments actually discriminate? Stored, post-run analysis."""
from analyze449 import *
def main():
    d=read('field',('rt','b','F','legacy','nom','fin','Y','q','ns','ng','gout','cost'));RT=Roots(d['rt']);n=len(d['rt']);ix=np.arange(n);Y=d['Y'].mean(1);T=d['cost'];u=1000*Y[ix[:,None],d['fin']]*(1-T/BUD);A=ARMS.index
    labs=('self','ordinary','ordinary_same_count','four_self');st={k:{z:np.zeros(n) for z in ('nonzero','belief_effect','process_effect','would_tie','brier_tie')} for k in labs};bids=np.zeros(n);actual_nonzero={};examples={};idx=-1
    for sh in rd(ROOT/'field'/'done.json')['shards']:
        p=ROOT/'field'/('raw_%d.jsonl.gz'%sh['i'])
        with gzip.open(p,'rb') as f:
            tags=(b'["admit449",',b'["choose449",',b'["sign449",',b'["read449",',b'["commitread449",',b'["seal449",')
            for line in f:
                if not line.startswith(tags):continue
                k,x=json.loads(line)
                if k=='admit449':
                    b,base,_=x
                    if not base['g']:continue
                    idx+=1;sg={};qrec={};events=[];gates=[];continue
                if k=='choose449' and x[0]=='self' and x[1]==0:bids[idx]=max(0,x[4]-x[3]);continue
                arm=x[0]
                if k=='sign449' and arm in labs:sg[arm,x[1]]=x[3]
                if k=='read449' and arm in labs:
                    arm,t,q,delta,obs,fee,nom,wp=x;c=sg[arm,t];p_tie=float(np.sum(np.asarray(c['prob'])[2::5]));v=st[arm];v['nonzero'][idx]+=int(delta!=0);v['belief_effect'][idx]+=int(nom!=c['unread_by_real_price'][fee]);v['process_effect'][idx]+=int(nom!=c['terminal_by_real_price'][obs%5][fee]);v['would_tie'][idx]+=p_tie;v['brier_tie'][idx]+=(p_tie-int(delta==0))**2
                    if arm=='self':events.append(dict(program=q,observed_net=delta,expected_tie=p_tie,whole_choice_if_no_reading=c['unread_by_real_price'][fee],whole_choice_if_only_end=c['terminal_by_real_price'][obs%5][fee],whole_choice_after_full=nom,fee=fee))
                if k=='commitread449' and arm=='self':gates.append(int(x[3]))
                if k=='seal449' and arm=='keep':
                    me=A('self');plain=A('ordinary');blind=A('yoked_unread');who=d['fin'][idx];old=d['legacy'][idx];ff=d['F'][idx];look=bool(events and any(e['whole_choice_after_full']!=e['whole_choice_if_only_end'] for e in events));v=dict(root=int(d['rt'][idx]),branch=int(d['b'][idx]),original_four=old,F=int(ff),tests=events,final_nom=int(d['nom'][idx,me]),natural_confirmation=gates,final=int(who[me]),ordinary=int(who[plain]),unread=int(who[blind]),later_delta_vs_F=float(Y[idx,who[me]]),later_delta_for_comparison=float(Y[idx,who[blind]]),cost=int(T[idx,me]))
                    for name,trigger in [('process_changes_nominee',look),('process_helps_vs_unread',look and Y[idx,who[me]]>Y[idx,who[blind]]),('process_hurts_vs_unread',look and Y[idx,who[me]]<Y[idx,who[blind]]),('beneficial_new_program',who[me] not in old and Y[idx,who[me]]>0)]:
                        if trigger and name not in examples:examples[name]=v
    assert idx+1==n
    obs={}
    for k in labs:
        count=d['ns'][:,A(k)];g=count>0;v=st[k];obs[k]=dict(cases=int(g.sum()),paid=int(count.sum()),actual_decisive=int(v['nonzero'].sum()),immediate_nominee_changed_by_evidence_same_price=int(v['belief_effect'].sum()),immediate_nominee_changed_by_process_beyond_end=int(v['process_effect'].sum()),observed_decisive_rate=RT.ci(v['nonzero']/np.maximum(1,count),g),predicted_decisive_rate=RT.ci(1-v['would_tie']/np.maximum(1,count),g),paid_tie_brier=RT.ci(v['brier_tie']/np.maximum(1,count),g))
    count=d['ns'][:,0];paired=RT.ci((st['self']['nonzero']-st['ordinary_same_count']['nonzero'])/np.maximum(1,count),count>0);pred_groups={}
    cut=np.median(bids[count>0]) if (count>0).any() else 0
    for k,g in [('no_scout',count==0),('scout_pred_below_or_at_median',(count>0)&(bids<=cut)),('scout_pred_above_median',(count>0)&(bids>cut))]:
        pred_groups[k]=dict(views=int(g.sum()),predicted_one_more_value_x1000=RT.ci(1000*bids,g),actual_whole_policy_vs_direct_area=RT.ci(u[:,0]-u[:,A('direct')],g))
    j0=A('self');gate_eligible=d['nom'][:,j0]!=d['F'];g=gate_eligible&(d['gout'][:,j0,0]==0);gate={}
    for k in ('self','gate3_same','best_fixed_same','learned_gate_same'):
        j=A(k);dur=d['ng'][:,j];assert np.array_equal(d['nom'][:,j0],d['nom'][:,j]);gate[k]=dict(entered=int(gate_eligible.sum()),first_test_tied=int(g.sum()),bought_again_after_first_tie=int((g&(dur>1)).sum()),verified_change_after_initial_tie=int((g&(d['fin'][:,j]!=d['F'])).sum()),value_on_initial_ties_area=RT.ci(u[:,j],g))
    out=dict(utc=time.time(),paid_readouts=obs,matched_count_decisive_rate_advantage=paired,choice_value=pred_groups,confirmations=gate,examples=examples,scope='Choice of current tests under equal per-case counts, learned stopping and forecast vs realized loop benefit; two possible scouts are not a single-trial causal label.');wr(ROOT/'choices.json',out);print(enc(dict(choice=obs['self'],matched=paired,gate=gate)))
if __name__=='__main__':main()
