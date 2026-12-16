from model456 import *
ARMS=['self','same_fee_unread','direct','ordinary_fit','ordinary_shared','force_read','force_unread','ordinary_force_read','ordinary_force_unread','copy_old','entropy_read','old_direct','hold_A']
SELF=0; KEY=['d','q','pre','nom','sent','deployed','fee','Averify','Bsent','Bdeployed','Bverify','used','symbol','seal']
def loadnets(ck):return [loadnet(f) for f in ck]
def freeze(nets,pub,log):
    forecasts0=[forecasts(n,pub) for n in nets];plans=[]
    for budget in BUD:
        bal=budget-int(pub['prefix']);P,O=forecasts0
        full=plan(P,bal,range(6));normal=plan(P,bal,[0]);ordinary=plan(O,bal,[0])
        stage=[]
        for arm in ARMS:
            K=ordinary if arm=='ordinary_fit' else normal if arm.startswith('ordinary') or arm=='copy_old' else full
            pred=O if arm=='ordinary_fit' else P
            d,q=K['d'],K['q'];want=K['ask']
            if arm in ('force_read','force_unread','ordinary_force_read','ordinary_force_unread','copy_old','entropy_read'):want=True
            if arm in ('direct','old_direct','hold_A'):want=False
            if arm=='entropy_read':d,q=map(int,np.unravel_index(K['info_matrix'].argmax(),(6,6)))
            q=q if want and bal>=42 else -1
            pre=K['direct'] if q<0 else int(K['unread_all'][q])
            if arm=='old_direct':pre=2
            if arm=='hold_A':pre=0
            if q>=0:
                after=K['dec_all'][d,q].copy()
                if arm in ('same_fee_unread','force_unread','ordinary_force_unread'):after[:]=pre
                if arm=='copy_old':after[:]=after[int(pub['obs'][0])]
                rec=dict(arm=arm,budget=budget,contrast=Q[d],test=Q[q],prior=pred['pr'][d],predicted_receipts=pred['lik'][d,:,q],
                         planned_nominations=after,unread=pre,expected_info=K['info_matrix'][d,q])
                log('locked_before_test',rec)
            else:
                after=None;log('locked_before_test',dict(arm=arm,budget=budget,test=None,nom=pre))
            stage.append((d,q,pre,after))
        plans.append(stage)
    return forecasts0[0],plans
def blind(nets,pub,A,B,log):
    P,stages=freeze(nets,pub,log);rows=[]
    # Shared physical CRN receipts may be cached across counterfactual arms. Each arm pays its own bill.
    for budget,stage in zip(BUD,stages):
        pr=[]
        for arm,(d,q,pre,after) in zip(ARMS,stage):
            bal=budget-int(pub['prefix']);sym=-1;fee=0;n=pre
            if q>=0:sym,fee=A.pair(111,Q[q]);n=int(after[sym]);bal-=fee
            log('post_before_verification',[arm,budget,q,sym,fee,pre,n])
            sent=n if bal>=168 else 0;ds,fs=A.verify(sent);af=int(fs.sum());bal-=af;dep=sent if ds.sum()>0 else 0
            bs=int(bal>=168);bd,bf=B.verify(2 if bs else 0);bc=int(bf.sum());bal-=bc;adopt=2 if bs and bd.sum()>0 else 0
            assert bal>=0
            rec=[d,q,pre,n,sent,dep,fee,af,bs,adopt,bc,budget-bal,sym,int(ds.sum())];pr.append(rec)
            log('closed_before_score',[arm,budget,ds,bd,rec])
        rows.append(pr)
    return dict(acts=np.array(rows,'i2'),prior=P['pr'].astype('f4'),lik=P['lik'].astype('f4'),marg=P['marginal'].astype('f4'))
