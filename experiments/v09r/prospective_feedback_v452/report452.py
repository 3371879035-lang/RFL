from model452 import *
def ci(z,roots,group=None):
    z=np.asarray(z,'f8')
    if not len(z):return None
    _,r,c=np.unique(roots,return_inverse=True,return_counts=True);w=1/c[r]
    g=r if group is None else np.unique(group,return_inverse=True)[1];a=np.bincount(g,weights=w*z);b=np.bincount(g,weights=w);arr=[];rng=np.random.default_rng(SEED+717)
    for _ in range(20):
        i=rng.integers(0,len(a),(100,len(a)));arr.extend(a[i].sum(1)/b[i].sum(1))
    return [float(a.sum()/b.sum()),*map(float,np.quantile(arr,[.025,.975]))]
def report(o,z,stats):
    P=z['policy'];y=z['Y'].mean(2);n=P[:,:,0];f=P[:,:,1];c=P[:,:,2];cp=P[:,:,3];q=P[:,:,6];w=z['loc'][:,0]*8+z['loc'][:,1];rt=z['root'];F=z['meta'][:,-1];u=(1-c/BUD)*y;idx=ARMS.index;allrows=np.ones(len(rt),bool);fore=z['fore']
    assert z['Y'].shape==(len(rt),len(ARMS),32) and np.max(c)<=BUD
    assert np.all(P[:,idx('forced_plan'),[3,6]]==P[:,idx('paid_fixed'),[3,6]]) and np.all((f!=F[:,None])==(P[:,:,5]>0))
    def one(name):
        i=idx(name);a=f[:,i]!=F
        return dict(J_x1000=ci(1000*u[:,i],rt),future_x1000=ci(1000*y[:,i],rt),steps=ci(c[:,i],rt),bought=int(sum(q[:,i]>=0)),
          adopted=int(sum(a)),adopted_better_tie_worse=[int(sum(a&h)) for h in (y[:,i]>0,y[:,i]==0,y[:,i]<0)],
          good_by_steps={str(b):int(sum(a&(y[:,i]>0)&(c[:,i]<=b))) for b in (84,126,168,210,252)})
    def delta(l,r,m=allrows):
        i=idx(l);j=idx(r);J=1000*(u[:,i]-u[:,j]);dy=y[:,i]-y[:,j];move=(f[:,i]!=f[:,j])&m
        return dict(n=int(sum(m)),roots=len(set(rt[m])),J_x1000=ci(J[m],rt[m]),cluster_J_x1000=ci(J[m],rt[m],w[m]),future_x1000=ci(1000*dy[m],rt[m]),steps=ci((c[:,i]-c[:,j])[m],rt[m]),
          same_fixed_scout_fee=bool(np.all(cp[m,i]==cp[m,j])),nom_diff=int(sum(m&(n[:,i]!=n[:,j]))),final_diff=int(sum(move)),
          J_better_tie_worse=[int(sum(m&a)) for a in (J>0,J==0,J<0)],changed_future_better_tie_worse=[int(sum(move&a)) for a in (dy>0,dy==0,dy<0)])
    pairs=[('self','ordinary'),('forced_plan','paid_fixed'),('forced_plan','forced_ordinary'),('self','yoked_ordinary'),('self','direct'),('self','no_calibration'),('self','v451_self'),('self','v451_ordinary'),('forced_plan','direct'),('paid_fixed','direct_fixed'),('forced_plan','paid_direct')]
    results={'%s-%s'%a:delta(*a) for a in pairs}
    groups={'all':allrows,'accepted':q[:,idx('self')]>=0,'declined':q[:,idx('self')]<0}
    cal={}
    for k,m in groups.items():
        cal[k]=dict(actual=delta('forced_plan','direct',m),raw_forecast_x1000=ci(1000*fore[m,0],rt[m]),calibrated_x1000=ci(1000*fore[m,1],rt[m]),predicted_steps=ci(BUD*fore[m,2],rt[m]),
          predicted_receipt_gain_x1000=ci(1000*fore[m,3],rt[m]),actual_receipt_only=delta('forced_plan','paid_fixed',m))
    cond=fore[:,6];marg=fore[:,7];real=fore[:,8]
    mech=dict(realized_nom_changes=int(sum(z['meta'][:,8]!=z['meta'][:,5])),
        predicted_mass_not_modal=ci(fore[:,9],rt),predicted_mass_not_fixed=ci(fore[:,10],rt),multi_plans_mass_outside_mode_ge_10pct=int(sum(fore[:,9]>=.1)),
        modeled_obs_nll=ci(-np.log(fore[:,4].clip(1e-150)),rt),prior_obs_nll=ci(-np.log(fore[:,5].clip(1e-150)),rt),
        measurable_rival_direction=int(sum(real!=0)),conditional_mse=ci((cond-real)**2,rt),marginal_mse=ci((marg-real)**2,rt),zero_mse=ci(real**2,rt),
        marginal_minus_conditional_mse=ci((marg-real)**2-(cond-real)**2,rt),
        conditional_sign_right_on_nonzero=int(sum((real!=0)&(np.sign(cond)==np.sign(real)))),marginal_sign_right_on_nonzero=int(sum((real!=0)&(np.sign(marg)==np.sign(real)))),
        conditional_direction_flips=int(sum(np.sign(marg)!=np.sign(cond))))
    r=dict(cases=len(rt),roots=len(set(rt)),shardwindows=len(set(w)),sources={k:int(sum(z['kind']==k)) for k in ('U','T')},
           training_and_field=stats,arms={a:one(a) for a in ARMS},comparisons=results,calibration=cal,precommitted_prediction=mech)
    with (o/'result.json').open('x',encoding='utf8') as f0:json.dump(r,f0,ensure_ascii=False,indent=2)
    def v(x):return '—' if x is None else '%.3f [%.3f, %.3f]'%tuple(x)
    def cnt(x):return '/'.join(map(str,x))
    names=dict(self='自选、按实测校准',ordinary='同网络普通补练',forced_plan='强制做所提问题，按回执提名',paid_fixed='同问题同实付，固定提名',forced_ordinary='强制做普通补练，按回执提名',direct='立即验证',no_calibration='用原始预估决定是否问',yoked_ordinary='同次数普通补练',direct_fixed='不问就验证该固定提名',v451_self='原V451自选',v451_ordinary='原V451普通补练',rival_paid='同实付，事前另一候选',paid_direct='同实付，验证原直接方案')
    L=['# V452｜事前计划与新场实测',f"两段训练实际 {stats['actor']['seconds']:.1f} + {stats['critic']['seconds']:.1f} 秒；冻结后盲场 {len(set(rt))} 个起点、{len(rt)} 个已获首问的局面、{len(set(w))} 个分片×窗口。每条路线32次独立普通应用。起点等权，方括号为95%配对重采样描述区间。净后果×1000不是胜率。",'','|方法|再问次数|总步数|净后果×1000|采用后优/平/劣|','|--|--:|--:|--:|--:|']
    for name,vv in r['arms'].items():L.append(f"|{names[name]}|{vv['bought']}|{v(vv['steps'])}|{v(vv['J_x1000'])}|{cnt(vv['adopted_better_tie_worse'])}|")
    L+=['','|配对比较|净后果差×1000|步数差|提名不同|采用不同|不同后优/平/劣|','|--|--:|--:|--:|--:|--:|']
    for a,b in pairs:
        h=results[a+'-'+b];L.append(f"|{names[a]} − {names[b]}|{v(h['J_x1000'])}|{v(h['steps'])}|{h['nom_diff']}|{h['final_diff']}|{cnt(h['changed_future_better_tie_worse'])}|")
    L+=['','|问题（不管模型是否愿意，都实际试）|局面数|原估值×1000|校准后×1000|配对实得×1000|','|--|--:|--:|--:|--:|']
    for k,vv in cal.items():L.append(f"|{k}|{vv['actual']['n']}|{v(vv['raw_forecast_x1000'])}|{v(vv['calibrated_x1000'])}|{v(vv['actual']['J_x1000'])}|")
    L+=['',f"预先固定的候选对：条件预测均方误差 {mech['conditional_mse'][0]:.8f}，忽略实际回执、按事前概率平均时为 {mech['marginal_mse'][0]:.8f}；固定猜两者无差 {mech['zero_mse'][0]:.8f}。该对实得非零净差 {mech['measurable_rival_direction']} 个，条件预测方向正确 {mech['conditional_sign_right_on_nonzero']}，事前平均方向正确 {mech['marginal_sign_right_on_nonzero']}。",'表与回执一致只说明执行忠实，不等于猜对。强制臂是研究计量，不是说自主策略买了所有问题。']
    (o/'RESULTS.md').write_text('\n'.join(L)+'\n',encoding='utf8');return r
