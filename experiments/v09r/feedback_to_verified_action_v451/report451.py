from pathlib import Path
import json,numpy as np
from model451 import ARMS,BUD,SEED
def ci(v,r,g=None):
    vals=np.asarray(v,'f8');r=np.asarray(r);u,ix,ct=np.unique(r,return_inverse=True,return_counts=True)
    if not len(u):return None
    wt=1/ct[ix];group=ix if g is None else np.unique(g,return_inverse=True)[1];a=np.bincount(group,weights=vals*wt);b=np.bincount(group,weights=wt)
    rng=np.random.default_rng(SEED+101);s=[]
    for j in range(0,2000,100):
        ii=rng.integers(0,len(a),(100,len(a)));s.extend(a[ii].sum(1)/b[ii].sum(1))
    return [float(a.sum()/b.sum()),*map(float,np.quantile(s,[.025,.975]))]
def report(o,d,tr):
    P=d['policy'];R=d['rt'];F=d['F'];E=d['evidence'];Y=d['future'].mean(2);G=d['group'];cost=P[:,:,2];J=(1-cost/BUD)*Y
    assert P.shape==(len(R),len(ARMS),9) and d['future'].shape==(len(R),len(ARMS),32)
    nom=P[:,:,0];act=P[:,:,1];pre=P[:,:,3];qn=P[:,:,6];first=P[:,:,7];second=P[:,:,8]
    assert np.all((cost>=0)&(cost<=BUD)) and np.all((act!=F[:,None])==(P[:,:,5]>0))
    i=ARMS.index('full')
    for k in ('same_questions_masked','same_questions_old_nom'):
        j=ARMS.index(k);assert np.array_equal(P[:,i,[3,6,7,8]],P[:,j,[3,6,7,8]])
    def summary(a,mask):
        j=ARMS.index(a);m=mask;more=m&(act[:,j]!=F)
        return dict(J_x1000=ci(1000*J[m,j],R[m]),future_x1000=ci(1000*Y[m,j],R[m]),steps=ci(cost[m,j],R[m]),
         inquiries=[int(np.sum(m&(qn[:,j]==z))) for z in (0,1,2)],adoptions=int(more.sum()),
         adopted_better_tied_worse=[int(v.sum()) for v in (more&(Y[:,j]>0),more&(Y[:,j]==0),more&(Y[:,j]<0))],
         favorable_by_steps={str(b):int((more&(Y[:,j]>0)&(cost[:,j]<=b)).sum()) for b in [84,126,168,210,252]})
    def compare(k,m):
        j=ARMS.index(k);diff=act[:,i]!=act[:,j];dy=Y[:,i]-Y[:,j];move=m&diff;dj=1000*(J[m,i]-J[m,j]);dc=cost[m,i]-cost[m,j]
        return dict(n=int(m.sum()),roots=len(np.unique(R[m])),J_x1000=ci(dj,R[m]),cluster_J_x1000=ci(dj,R[m],G[m]),future_x1000=ci(1000*dy[m],R[m]),steps=ci(dc,R[m]),
         prior_paidstep_diff=ci(pre[m,i]-pre[m,j],R[m]),different_nominee=int(np.sum(m&(nom[:,i]!=nom[:,j]))),different_final=int(move.sum()),
         changed_better_tied_worse=[int(np.sum(move&v)) for v in (dy>0,dy==0,dy<0)],
         also_F_more_cost=int(np.sum(m&(act[:,i]==F)&(act[:,j]==F)&(cost[:,i]>cost[:,j]))),
         favorable_earlier_cut168=int(np.sum(m&(Y[:,i]>0)&(cost[:,i]<=168)))-int(np.sum(m&(Y[:,j]>0)&(cost[:,j]<=168))))
    all=np.ones(len(R),bool);active=E[:,0]>=0;bought=E[:,1]>=0
    eq=dict(active=int(active.sum()),asks2=int(bought.sum()),masked_also_asks=int(np.sum(active&(E[:,2]>=0))),
        decision_flip=int(np.sum(active&((E[:,1]>=0)!=(E[:,2]>=0)))),different_question_if_both=int(np.sum(bought&(E[:,2]>=0)&(E[:,2]!=E[:,1]))),
        both_ask=int(np.sum(bought&(E[:,2]>=0))),immediate_nominee_changed=int(np.sum(active&(E[:,3]!=E[:,4]))),
        when_bought_vs_stop=compare('stop_after_first',bought),avg_predicted_deltaJ_x1000_if_bought=ci(1000*d['forecast'][bought,1],R[bought]),avg_predicted_delta_steps_if_bought=ci(d['forecast'][bought,2],R[bought]))
    res=dict(cases=len(R),roots=len(np.unique(R)),shard_windows=len(np.unique(G)),sources={k:int(np.sum(d['kind']==k)) for k in ('U','T')},training=tr,
       arms={a:summary(a,all) for a in ARMS},comparisons={'full-'+a:compare(a,all) for a in ARMS if a!='full'},
       post_first={a:compare(a,active) for a in ['ordinary','stop_after_first','same_questions_masked','same_questions_old_nom']},receipt=eq)
    def v(x):return '—' if x is None else '%.3f [%.3f, %.3f]'%tuple(x)
    def counts(x):return '/'.join(map(str,x))
    names=dict(full='新模型自选',ordinary='新模型普通补练',same_questions_masked='同问题同费用、提名前遮住回执',no_price='新模型不加资源价',stop_after_first='首问后直接验证',same_questions_old_nom='同问题、同回执、旧提名',old_self='V450自选',old_ordinary='V450普通补练',old_ordinary_after_prefix='同首问后V450普通补练',old_direct='不额外问、原普通验证')
    L=['# V451｜训练与原生盲测结果',f"实际训练 {tr['seconds']:.1f} 秒、{tr['steps']} 次参数更新、{tr['roots']} 个训练起点；新盲场 {res['roots']} 个起点、{len(R)} 个适用局面。不同枝不是独立种子。J 为 252 步净后果，不是胜率。各数按起点等权；方括号是起点配对重采样的95%描述区间。",'','|方法|净后果 ×1000|环境步|问0/1/2次|采用后优/平/劣|','|--|--:|--:|--:|--:|']
    for a in ARMS:
        s=res['arms'][a];L.append(f"|{names[a]}|{v(s['J_x1000'])}|{v(s['steps'])}|{counts(s['inquiries'])}|{counts(s['adopted_better_tied_worse'])}|")
    L+=['','|自选减对照|净后果差 ×1000|步数差|提名不同|最后行动不同|其中后续优/平/劣|','|--|--:|--:|--:|--:|--:|']
    for a in ARMS[1:]:
        s=res['comparisons']['full-'+a];L.append(f"|{names[a]}|{v(s['J_x1000'])}|{v(s['steps'])}|{s['different_nominee']}|{s['different_final']}|{counts(s['changed_better_tied_worse'])}|")
    L+=['',f"在 {eq['active']} 个共享首问的局面，只遮住首问结果时，继续/停止翻转 {eq['decision_flip']} 次；两边都继续的 {eq['both_ask']} 次中，{eq['different_question_if_both']} 次换了问题。",f"实际买下的 {eq['asks2']} 个第二问都有同首问后立即验证的实测对照。预测未来净改善（×1000）：{v(eq['avg_predicted_deltaJ_x1000_if_bought'])}；实际：{v(eq['when_bought_vs_stop']['J_x1000'])}。预测多花步数：{v(eq['avg_predicted_delta_steps_if_bought'])}；实际：{v(eq['when_bought_vs_stop']['steps'])}。",'','遮住回执对照只遮提名前的历史内容，额外试验的动作与实付费用逐案完全相同，之后仍各自真实验证。同问题用旧提名不是重新训练。未做跨任务知识迁移或开放式原因生成测试。']
    with (o/'result.json').open('x',encoding='utf8') as f:json.dump(res,f,ensure_ascii=False,indent=2)
    (o/'RESULTS.md').write_text('\n'.join(L)+'\n',encoding='utf8');return res
