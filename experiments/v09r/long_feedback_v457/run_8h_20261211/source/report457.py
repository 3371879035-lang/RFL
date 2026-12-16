"""Analyze once after the final freeze. One paired observational unit is a new two-dossier stream."""
from arena457 import *
from report456 import join,bounds
def report(out):
    conf=p.rd(out/'contract.json');hh=conf['snapshots_hours'];z,g=join(out,'field');ii=np.arange(len(g));n=len(g)
    positive=((z['vd'].sum(-1)>0)&(z['yb'].mean(-1)>0)).any(-1)
    raw=z['hb'].sum(-1);sign=1+np.sign(raw[:,m.R]-raw[:,m.L]);S={};C={};D={};V={}
    for t,h in enumerate(hh):
        S[h]={};C[h]={};D[h]={};V[h]={}
        for j,name in enumerate(BR):
            a=dict(zip(KEY2,z['acts'][:,t,j].T));D[h][name]=a;q=a['q'].astype(int);ask=q>=0;sel=ii[ask];d=a['d'][sel].astype(int)
            sent=a['sent'].astype(int);bs=a['Bsent'].astype(bool);budget=conf['primary_budget'];available=budget-z['prefix']-a['fee']
            assert np.array_equal(a['symbol'][sel],z['z'][sel,0,q[sel]]) and np.array_equal(a['fee'][sel],z['qfee'][sel,0,q[sel]])
            assert np.array_equal(sent,np.where(available>=168,a['nom'],0))
            gate=z['vd'][ii,sent].sum(-1)>0
            assert np.array_equal(a['deployed'],np.where(gate,sent,0))
            assert np.array_equal(bs,(a['B_intent']>0)&(available-z['vfee'][ii,sent].sum(-1)>=168))
            bdep=bs&(z['bv'].sum(-1)>0);assert np.array_equal(a['Bdeployed'],2*bdep)
            assert np.array_equal(a['used'],z['prefix']+a['fee']+z['vfee'][ii,sent].sum(-1)+bs*z['bc'].sum(-1)) and (a['used']<=budget).all()
            av=z['yb'][ii,a['deployed'].astype(int)].mean(-1);bv=bdep*z['by'].mean(-1);v=500*(av+bv);V[h][name]=v
            s=dict(questions=int(ask.sum()),candidate_vs_candidate=int((q>=3).sum()),insensitive_purchases=int(a['all_symbols_same'].sum()),
                opportunities=int(positive.sum()),asked_on_opportunity=int((ask&positive).sum()),asked_off_opportunity=int((ask&~positive).sum()),
                A_nom_verify=int((sent>0).sum()),A_adopt=int((a['deployed']>0).sum()),A_better=int((av>0).sum()),A_worse=int((av<0).sum()),
                missed_opportunities=int((positive&(av<=0)).sum()),B_verified=int(bs.sum()),B_adopted=int(bdep.sum()),mean_actual_steps=float(a['used'].mean()),
                ordinary_effect_per1000=bounds(v,g))
            if name in READ and len(sel):
                k=READ.index(name);i0=np.arange(len(sel));prior=z['pr'][sel,t,k].astype(float);lik=z['lk'][sel,t,k].astype(float)
                assert np.allclose(prior.sum(1),1,atol=2.e-5) and np.allclose(lik.sum(-1),1,atol=2.e-5)
                obs=a['symbol'][sel].astype(int);pr=prior*lik[i0,:,obs];pr/=pr.sum(1)[:,None]
                truth=sign[sel,d].astype(int);lift=np.log(pr[i0,truth])-np.log(prior[i0,truth])
                s.update(n_precommitted_checked=len(sel),proper_log_lift=bounds(lift,g[sel]),changed_principal_hypothesis=int((pr.argmax(1)!=prior.argmax(1)).sum()),
                         log_loss_prior_post=[float(-np.log(x[i0,truth]).mean()) for x in (prior,pr)])
            S[h][name]=s
        for l,r in [('can_self','can_unread'),('can_self','can_direct'),('can_self','can_ordinary'),('can_force_read','can_force_unread')]:
            a,b=D[h][l],D[h][r];v=V[h][l]-V[h][r]
            if r.endswith('unread'):
                for k in ('d','q','symbol','fee','pre'):assert np.array_equal(a[k],b[k])
            C[h][l+' - '+r]=dict(nom_changed=int((a['nom']!=b['nom']).sum()),A_adoption_changed=int((a['deployed']!=b['deployed']).sum()),
              B_adoption_changed=int((a['Bdeployed']!=b['Bdeployed']).sum()),better_flat_worse=[int((v>0).sum()),int((v==0).sum()),int((v<0).sum())],
              paired_effect_per1000=bounds(v,g),paired_cost_steps=bounds(a['used']-b['used'],g))
    h=hh[-1];u='can_self';b='can_unread';delta=V[h][u]-V[0][u];read_gain=(V[h][u]-V[h][b])-(V[0][u]-V[0][b])
    tr=p.rd(out/'train_done.json');field=p.rd(out/'field_done.json')
    outj=dict(hours=hh,train=tr,field=field,streams=len(np.unique(z['roots'][:,0])),scenarios=n,clusters=len(np.unique(g)),
        available_opportunities=int(positive.sum()),stages=S,same_stage_pairs=C,
        final_vs_start=dict(whole_effect_per1000=bounds(delta,g),better_flat_worse=[int((delta>0).sum()),int((delta==0).sum()),int((delta<0).sum())],
             extra_reading_effect_per1000=bounds(read_gain,g)))
    p.wr(out/'results.json',outj)
    def ci(x):return f'{x[0]:+.2f} [{x[1]:+.2f}, {x[2]:+.2f}]'
    txt=['# 额外八小时训练：反馈是否改变了实践','',f'真实采样与优化 {tr["seconds"]/3600:.3f} 小时，其中两个模型共用的优化段 {tr["update_seconds"]/60:.1f} 分钟。继承 {tr["inherited_streams"]} 条训练流，另采集 {tr["new_streams"]} 条；每网新增 {tr["added_steps"]} 次更新。冻结后用 {outj["streams"]} 条全新双任务流（保持/切换规则，共 {n} 个场景）作分片配对对照。不是独立重复训练。','',
      f'事后完整实试识别出 {int(positive.sum())} 个有可采用有益方案的场景；这项事后信息完全不供现场选题使用。','',
      '| 额外训练小时 | 主动问 | 问在有机会处 | A 有益采用（含直接验证） | 读相比同费不读：改送验 / 改A采用 | 两任务后来较好 / 相同 / 较差 | 读−不读效果×1000 | 自主−普通补练效果×1000 | 平均实际步数 |','|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for h in hh:
        s=S[h][u];c=C[h]['can_self - can_unread'];a=C[h]['can_self - can_ordinary']
        txt.append(f'| {h} | {s["questions"]} | {s["asked_on_opportunity"]} | {s["A_better"]} | {c["nom_changed"]} / {c["A_adoption_changed"]} | {"/".join(map(str,c["better_flat_worse"]))} | {ci(c["paired_effect_per1000"])} | {ci(a["paired_effect_per1000"])} | {s["mean_actual_steps"]:.1f} |')
    txt+=['',f'8小时与续训起点比较，整套自主行为的配对效果差 ×1000：{ci(outj["final_vs_start"]["whole_effect_per1000"])}。读反馈相对同题同费不读的增量，与起点相比变化：{ci(outj["final_vs_start"]["extra_reading_effect_per1000"])}。两者含义不同：前者包括直接选择和 B 机会估计的改变，不能自动归功于读取反馈。','',
        '表中效果为两任务相对各自原方案的后续普通外部效果平均、乘1000，不是胜率。区间为按采集窗/分片配对的描述性95%重抽样区间。一次训练初始化、固定的三个可执行候选；无提升、退步或不能区分都保留。不把是否提问本身当成成效。','',
        '[全部指标和各盲对照](results.json) · [事前范围](contract.json) · [冻结权重](freeze.json)']
    (out/'findings.md').write_text('\n'.join(txt)+'\n',encoding='utf8')
if __name__=='__main__':
    import sys
    report(Path(sys.argv[1]).resolve())
