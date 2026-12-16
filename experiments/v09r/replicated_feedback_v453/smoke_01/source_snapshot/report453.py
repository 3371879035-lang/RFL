from model453 import *
from collections import Counter
from pathlib import Path
def ci(x,r,grp=None):
    x=np.asarray(x,'f8');r=np.asarray(r)
    if not len(x):return None
    rr,ix,n=np.unique(r,return_inverse=True,return_counts=True);wt=1/n[ix];v=ix if grp is None else np.unique(grp,return_inverse=True)[1]
    a=np.bincount(v,weights=x*wt);b=np.bincount(v,weights=wt);rng=np.random.default_rng(SEED+13);u=[]
    for _ in range(15):
        h=rng.integers(len(a),size=(100,len(a)));u.extend(a[h].sum(1)/b[h].sum(1))
    return [float(a.sum()/b.sum()),*map(float,np.quantile(u,[.025,.975]))]
def analyze(z):
    r=z['root'];loc=z['loc'];cl=loc[:,0]*10+loc[:,1];pol=z['policy'];y=z['Y'].mean(-1);q,nom,fin,bill,c,total=pol.transpose(2,0,1)
    F=z['F'];J=(1-c/BUD)*y;arms={};diff={};i=ARMS.index
    for k,name in enumerate(ARMS):
        changed=fin[:,k]!=F;new=fin[:,k]>=16;yy=y[:,k]
        arms[name]=dict(asked=int(sum(q[:,k]>=0)),asked_new=int(sum(q[:,k]>=16)),nominated_new=int(sum(nom[:,k]>=16)),kept_new=int(sum(new)),
            new_future=[int(sum(new&p)) for p in (yy>0,yy==0,yy<0)],adopt=int(changed.sum()),adopt_future=[int(sum(changed&p)) for p in (yy>0,yy==0,yy<0)],
            steps=ci(c[:,k],r),future1000=ci(1000*yy,r),J1000=ci(1000*J[:,k],r),
            good_by_steps={str(b):int(sum(changed&(yy>0)&(c[:,k]<=b))) for b in (84,126,168,210,252)})
    for a,b in [('self','ordinary'),('self','yoked_ordinary'),('self','paid_fixed'),('self','direct'),('self','old_space'),('self','v451'),('forced_plan','forced_fixed'),('forced_plan','forced_ordinary')]:
        l=i(a);k=i(b);dJ=1000*(J[:,l]-J[:,k]);df=fin[:,l]!=fin[:,k];dy=y[:,l]-y[:,k]
        diff[a+'-'+b]=dict(J1000=ci(dJ,r),clusterJ=ci(dJ,r,cl),steps=ci(c[:,l]-c[:,k],r),future1000=ci(1000*dy,r),nominations=int(sum(nom[:,l]!=nom[:,k])),actions=int(sum(df)),
            future_sign=[int(sum(df&p)) for p in (dy>0,dy==0,dy<0)],same_probe_cost=bool(np.array_equal(bill[:,l],bill[:,k])))
    # Process-only diagnostic: does one true receipt help to predict OTHER actual receipts for the same precommitted question?
    allidx=np.arange(len(r));o=z['o'];pre=z['pr'];po=z['post_obs'];one=[];two=[]
    for a in range(R):
        for b in range(R):
            if a==b:continue
            one.append(-np.log(pre[allidx,o[:,b]].clip(1e-15)));two.append(-np.log(po[allidx,a,o[:,b]].clip(1e-15)))
    lp0=np.mean(one,0);lp1=np.mean(two,0)
    d=z['pair_y'][:,0]-z['pair_y'][:,1];truth=d.mean(1);p0=z['pt0'];pp=z['pt']
    rm0=(truth-p0)**2;rm1=((truth[:,None]-pp)**2).mean(1)
    nz=truth!=0;steady=(np.sign(d[:,:16].mean(1))==np.sign(d[:,16:].mean(1)))&nz&(d[:,:16].mean(1)!=0)&(d[:,16:].mean(1)!=0)
    def sign(m):
        a=np.sign(p0[m])==np.sign(truth[m]);b=np.sign(pp[m,0])==np.sign(truth[m])
        return dict(n=int(sum(m)),base_correct=int(a.sum()),receipt_correct=int(b.sum()),wrong_to_right=int(sum(~a&b)),right_to_wrong=int(sum(a&~b)))
    # Proper log score on the future distributions for BOTH preregistered rivals, regardless of adoption.
    yy=z['pair_y']+2;ii=np.arange(len(r))[:,None,None];jj=np.arange(2)[None,:,None]
    L0=-np.log(z['yd0'][ii,jj,yy].clip(1e-15)).mean((1,2));L1=np.mean([-np.log(z['yd'][:,a][ii,jj,yy].clip(1e-15)).mean((1,2)) for a in range(R)],0)
    rep=z['rep'];rn=rep[:,:,i('forced_plan'),1];ra=rep[:,:,i('forced_plan'),2];u=lambda a:np.any(a!=a[:,:1],axis=1)
    rp_y=z['rep_y'];l=i('forced_plan');k=i('forced_fixed');fj=((1-rep[:,:,l,4]/BUD)*rp_y[:,:,l]-(1-rep[:,:,k,4]/BUD)*rp_y[:,:,k]).mean(1)
    me=dict(receipt_varies=int(u(o).sum()),nomination_varies=int(u(rn).sum()),deployment_varies=int(u(ra).sum()),
        next_receipt_nll_prior=ci(lp0,r),next_receipt_nll_after=ci(lp1,r),next_receipt_gain=ci(lp0-lp1,r),
        future_pair_mse_prior=ci(rm0,r),future_pair_mse_after=ci(rm1,r),future_pair_mse_gain=ci(rm0-rm1,r),
        future_pair_nll_gain=ci(L0-L1,r),rival_direction=sign(nz),rival_direction_two_halves=sign(steady),
        named_new_rival=int(sum((z['rival']>=16)|(z['fixed']>=16))),pre_replicate_averaged_fixed_contrast_J1000=ci(1000*fj,r),
        would_buy=int(z['would_buy'].sum()))
    return dict(cases=len(r),roots=len(set(r)),source_counts=dict(Counter(z['k'].tolist())),arms=arms,paired=diff,mechanism=me)
def publish(folder,result,tm):
    def f(x):return '%.3f [%.3f, %.3f]'%tuple(x)
    s=['# V453 冻结新场结果',f"真实采样与更新 {tm:.1f} 秒。{result['roots']} 个数值起点，{result['cases']} 个首问后局面。主表每个局面只取预定的第一个新回执；均值起点等权，方括号为配对重采样95%描述区间。", '',
    '|策略|问第二次|平均实付步|净后果×1000|实际采用 优/平/劣|其中新位置 优/平/劣|126/168步内有效采用|','|--|--:|--:|--:|--:|--:|--:|']
    for k,a in result['arms'].items():
        t=lambda k:'/'.join(map(str,a[k]));s.append(f"|{k}|{a['asked']}|{f(a['steps'])}|{f(a['J1000'])}|{t('adopt_future')}|{t('new_future')}|{a['good_by_steps']['126']}/{a['good_by_steps']['168']}|")
    s+=['','|配对比较|净后果差×1000|平均实付步差|提名/最终行动不同|最终不同时后续优/平/劣|','|--|--:|--:|--:|--:|']
    for k,a in result['paired'].items():s.append(f"|{k}|{f(a['J1000'])}|{f(a['steps'])}|{a['nominations']}/{a['actions']}|{'/'.join(map(str,a['future_sign']))}|")
    m=result['mechanism'];s+=['',f"相同历史、同一问题换四次扰动：{m['receipt_varies']} 个局面收到不止一种回执，{m['nomination_varies']} 个提出过不同改法，{m['deployment_varies']} 个最终行动不同。四份回执不是四个独立起点。",
        f"读一份回执对另一份回执的对数损失改善 {f(m['next_receipt_gain'])}；对事前双候选未来差值的均方误差改善 {m['future_pair_mse_gain']}，对双候选未来分布的对数损失改善 {f(m['future_pair_nll_gain'])}。正值表示改善。",
        f"事前候选未来实测非零方向 {m['rival_direction']}；后续32次分半均同一非零方向 {m['rival_direction_two_halves']}。"]
    (folder/'RESULTS.md').write_text('\n'.join(s)+'\n',encoding='utf8')
