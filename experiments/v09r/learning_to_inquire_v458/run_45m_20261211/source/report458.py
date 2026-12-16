"""Final held-out readback. Actual enrolled trajectories, real price, plus hindsight audit clearly separated."""
from arena458 import *
from report456 import join,bounds
def report(out):
    z,g=join(out,'field');N=len(g);ix=np.arange(N);valid=z['full_queue'].astype(bool)
    Y=z['yb'].mean(-1);V=z['vd'].sum(-1)>0;fee=z['vfee'].sum(-1);bg=z['by'].mean(-1)*(z['bv'].sum(-1)>0)
    def trial(nom,pay):
        remain=BUD-z['prefix']-pay;sent=np.where(remain>=168,nom,0);act=sent*V[ix,sent];af=fee[ix,sent]
        bs=(z['wantB']>0)&(remain-af>=168);bd=2*(bs&(z['bv'].sum(-1)>0));bc=bs*z['bc'].sum(-1)
        return sent,act,bs,bd,af,bc,500*(Y[ix,act]+bs*bg)
    # The six physical receipt branches were not accessible to the agent before selection.
    audited=[];auditn=[]
    for q0 in range(6):
        pay=z['qfee'][:,0,q0];sy=z['z'][:,0,q0];n1=z['table6'][ix,q0,sy];n0=z['seal6'][:,q0]
        v1=trial(n1,pay)[-1];v0=trial(n0,pay)[-1];audited.append(v1-v0);auditn.append(n1!=n0)
    aud=np.stack(audited,1);possible=(aud>0).any(1);avoidable=(aud<0).any(1)
    apos=(V&(Y>0)).any(1)
    S={};R={};A={};values={};diffs={};examples={}
    for j,nm in enumerate(ARM):
        a=dict(zip(KEY,z['acts'][:,j].T));A[nm]=a;sel=valid if nm.startswith('slot_') else np.ones(N,bool)
        at=ix[sel];q=a['q'].astype(int);ask=(q>=0)&sel;inv=ix[ask];price=np.where(q>=0,z['qfee'][ix,0,q.clip(min=0)],0)
        assert np.array_equal(a['fee'][sel],price[sel]) and np.array_equal(a['symbol'][ask],z['z'][inv,0,q[ask]])
        nom=a['nom'].clip(min=0).astype(int);sent,ad,bs,bd,af,bc,v=trial(nom,price);values[nm]=v
        for k,x in [('sent',sent),('deployed',ad),('Bsent',bs),('Bdeployed',bd),('Averify',af),('Bverify',bc),
                    ('used',z['prefix']+price+af+bc)]:
            assert np.array_equal(a[k][sel],x[sel]),(nm,k)
        assert (a['used'][sel]<=BUD).all()
        if nm.startswith('slot_'):
            gr=np.column_stack((z['queue'][sel],z['switch'][sel]));_,gix,sz=np.unique(gr,axis=0,return_inverse=True,return_counts=True)
            assert (sz==BATCH).all() and (np.bincount(gix,weights=ask[sel])==1).all(),nm
        S[nm]=dict(settings=len(at),asked=len(inv),nonF=int((ask&(q>=3)).sum()),asked_where_A_can_improve=int((ask&apos).sum()),
            available_positive_reading_sites=int((sel&possible).sum()),asked_at_a_positive_reading_site=int((ask&possible).sum()),
            chosen_q_would_help_old_reader=int((aud[inv,q[ask]]>0).sum()),chosen_q_would_hurt_old_reader=int((aud[inv,q[ask]]<0).sum()),
            A_pass=int((ad[sel]!=0).sum()),A_better=int((Y[at,ad[sel]]>0).sum()),A_harm=int((Y[at,ad[sel]]<0).sum()),B_pass=int((bd[sel]!=0).sum()),
            mean_spent=float(a['used'][sel].mean()),mean_effect_per1000=bounds(v[sel],g[sel]))
    for nm in ARM:
        if nm.endswith('_unread') or nm=='direct':continue
        a=A[nm];b=A[nm+'_unread'];valid0=valid if nm.startswith('slot_') else np.ones(N,bool)
        for k in ('q','d','pre','fee','symbol'):assert np.array_equal(a[k][valid0],b[k][valid0]),(nm,k)
        d=values[nm]-values[nm+'_unread'];diffs[nm]=d;asked=(a['q']>=0)&valid0
        if 'ordinary' not in nm:
            q=a['q'][asked];assert np.allclose(aud[ix[asked],q],d[asked]),nm
        R[nm]=dict(asked=int(asked.sum()),nominations=int(((a['nom']!=b['nom'])&valid0).sum()),deploy_A=int(((a['deployed']!=b['deployed'])&valid0).sum()),
            deploy_B=int(((a['Bdeployed']!=b['Bdeployed'])&valid0).sum()),good_flat_bad=list(map(int,[np.sum(d[valid0]>0),np.sum(d[valid0]==0),np.sum(d[valid0]<0)])),
            effect_per1000=bounds(d[valid0],g[valid0]),cost_difference=bounds((a['used']-b['used'])[valid0],g[valid0]))
        if nm in METHOD and asked.any():
            j=METHOD.index(nm);sel=ix[asked];v=z['evidence'][asked,j];pr=v[:,:3];ll=v[:,3:];post=pr*ll;post/=post.sum(1,keepdims=True)
            assert np.allclose(pr.sum(1),1,atol=2e-5)
            direction=a['d'][asked];hb=z['hb'][asked].sum(-1);i0=np.arange(len(sel))
            truth=(1+np.sign(hb[i0,m.R[direction]]-hb[i0,m.L[direction]])).astype(int)
            lift=np.log(post[i0,truth])-np.log(pr[i0,truth]);R[nm]['prospective_log_lift_nats']=bounds(lift,g[asked])
            ex=[]
            for word,vv in [('better',d>0),('worse',d<0),('changed_but_flat',(d==0)&(a['nom']!=b['nom']))]:
                ixs=np.flatnonzero(vv&asked)
                if not len(ixs):continue
                i=int(ixs[0]);j0=int(np.searchsorted(sel,i));q=int(a['q'][i]);n=int(a['nom'][i]);un=int(b['nom'][i]);ra=int(a['deployed'][i]);ua=int(b['deployed'][i])
                ex.append(dict(label=word,A_root=int(z['roots'][i,0]),switch=int(z['switch'][i]),tested=w.Q[q],rivals=w.Q[a['d'][i]],token=int(a['symbol'][i]),
                    likelihood_of_actual=ll[j0].tolist(),prior=pr[j0].tolist(),posterior=post[j0].tolist(),before_after=[un,n],deployed=[ua,ra],check_if_sent=(z['vd'][i,a['sent'][i]].tolist() if a['sent'][i] else []),
                    sum32_A_unread_read=[int(z['yb'][i,ua].sum()),int(z['yb'][i,ra].sum())],B_dep_unread_read=[int(b['Bdeployed'][i]),int(a['Bdeployed'][i])]))
            examples[nm]=ex
    pairs={}
    for l,r in [('credit','old'),('credit','ordinary'),('credit','masked'),('credit','direct'),('slot_credit','slot_old'),('slot_credit','slot_masked'),
        ('slot_credit','slot_ordinary'),('slot_credit','slot_newplace_oldq'),('slot_credit','slot_oldplace_newq')]:
        msk=valid if l.startswith('slot_') else np.ones(N,bool);dv=values[l]-values[r]
        pairs[l+' - '+r]=dict(whole_effect_per1000=bounds(dv[msk],g[msk]),extra_reading_effect_per1000=bounds((diffs[l]-diffs.get(r,0))[msk],g[msk]),
              whole_good_flat_bad=list(map(int,[(dv[msk]>0).sum(),(dv[msk]==0).sum(),(dv[msk]<0).sum()])),steps=bounds((A[l]['used']-A[r]['used'])[msk],g[msk]),
              same_paid_question=int(((A[l]['q']==A[r]['q'])&(A[l]['q']>=0)&msk).sum()))
    audit=dict(n=N,any_positive=int(possible.sum()),any_harm=int(avoidable.sum()),A_gated_positive=int(apos.sum()),
              any_positive_without_A_positive=int((possible&~apos).sum()),both=int((possible&apos).sum()),complete_queue_settings=int(valid.sum()),
              distinct_streams=len(np.unique(z['roots'][:,0])),positive_question_branches=int((aud>0).sum()),harmful_question_branches=int((aud<0).sum()))
    train=p.rd(out/'train_done.json');field=p.rd(out/'field_done.json')
    p.wr(out/'results.json',dict(train=train,field=field,opportunity_audit=audit,metrics=S,reading_pairs=R,method_pairs=pairs,examples=examples))
    txt=['# V458 实测｜模型有没有学会把实际反馈用在值得查的地方？','',
        f'本轮 8 小时读者与普通补练网络全程冻结。估值头各训练 {train["steps_per_head"]:,} 步：回放 {train["old_streams"]:,} 条既有训练流，另做 {train["new_streams"]:,} 条新实践，其中 {train["train_targets"]:,} 条有真实已买回执可用于估值学习。采样及优化 {train["seconds"]/60:.1f} 分钟，含参数更新段 {train["update_seconds"]/60:.1f} 分钟。测试为另外 {audit["distinct_streams"]} 条双任务流，保持/变化合计 {N} 个场景；其中 {audit["complete_queue_settings"]} 个场景还进入相同问题名额的比较。新测试既不训练，也不挑检查点。','',
        '## 读同一个问题的真实回执，有没有改变后面的普通行动？','',
        '| 分配/试验方式 | 真实提问 | 改送验 / 改A采用 | 读比同题同费不读：好 / 同 / 差 | 分配真正有用的问题（六问事后核对） | 每场实际步数 | 读−不读外部效果×1000 [区间] |',
        '|---|---:|---:|---:|---:|---:|---:|']
    cn=dict(credit='新：用实际同费分支差估值',old='旧：8小时调查策略',ordinary='单独训练的普通补练',masked='消融：估值头看不到回执类型',newplace_oldq='新选位置，旧题',oldplace_newq='旧选位置，新题')
    def ci(a):return f'{a[0]:+.2f} [{a[1]:+.2f}, {a[2]:+.2f}]'
    for name in ['credit','old','ordinary','masked','slot_credit','slot_old','slot_ordinary','slot_masked','slot_newplace_oldq','slot_oldplace_newq']:
        ss,rr=S[name],R[name];label=('每四条统一一问：' if name.startswith('slot_') else '')+cn[name.removeprefix('slot_')]
        audit_col=str(ss['chosen_q_would_help_old_reader']) if 'ordinary' not in name else '—（不同读者）'
        txt.append(f'| {label} | {ss["asked"]} | {rr["nominations"]}/{rr["deploy_A"]} | {"/".join(map(str,rr["good_flat_bad"]))} | {audit_col} | {ss["mean_spent"]:.1f} | {ci(rr["effect_per1000"])} |')
    txt+=['','## 分清调查的贡献与整套策略的表现','',
       '| 配对方法 | 整套普通结果差 ×1000 | 读回执增量的差 ×1000 | 实花步数差 |','|---|---:|---:|---:|']
    for nm,pp in pairs.items():txt.append(f'| {nm} | {ci(pp["whole_effect_per1000"])} | {ci(pp["extra_reading_effect_per1000"])} | {ci(pp["steps"])} |')
    txt+=['',f'事后六题逐项核对：{audit["any_positive"]}/{N} 个场景至少存在一道题，其真实回执会让固定读者比同题不读做得更好；{audit["any_harm"]} 个场景存在会使它做得更差的题。共有 {audit["A_gated_positive"]} 个场景有可采用且以后更好的 A 改法。这不是同一件事：有 {audit["any_positive_without_A_positive"]} 个场景的有用问题并不伴随 A 有可采用的有益改法。所有未选题的事后成绩都未进入现场策略。费用按真实账，固定名额不是自主发生。','',
       '单位：两任务对原案的平均外部后果乘1000，不是成功率。区间按采集窗/分片成块配对重抽样；四案组及同一任务的两个律均在同一块内。一次训练初始化及有限候选。','',
       '[完整数值和正负案例](results.json) · [训练记录](train_done.json) · [采样前约定](source/PROTOCOL.md)']
    (out/'findings.md').write_text('\n'.join(txt)+'\n',encoding='utf8')
if __name__=='__main__':
    import sys
    report(Path(sys.argv[1]).resolve())
