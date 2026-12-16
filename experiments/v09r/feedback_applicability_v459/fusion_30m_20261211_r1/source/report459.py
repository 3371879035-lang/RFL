"""One row per field scenario, not per branch or per network. Seeds remain separately visible."""
from field459 import *
from report456 import bounds
def summarize(out):
    zs=[];groups=[]
    for d in sorted(out.glob('field_[0-9][0-9][0-9]')):
        for rec in p.rd(d/'manifest.json')['shards']:
            assert p.dig(d/rec['file'])==rec['data'] and p.dig(d/f"raw_{rec['i']}.jsonl.gz")==rec['raw']
            if not rec['rows']:continue
            with np.load(d/rec['file']) as f:zs.append({k:f[k] for k in f.files})
            groups.extend([d.name+':'+str(rec['i'])]*rec['rows'])
    z={k:np.concatenate([b[k] for b in zs]) for k in zs[0]}
    n=len(groups);grp=np.array(groups);i=np.arange(n);roots=z['roots'][:,0];reg=z['switch'];v=z['vd'].sum(-1);vc=z['vfee'].sum(-1)
    y=z['yb'].mean(-1);by=z['by'].mean(-1);vp=z['bv'].sum(-1)>0;bfee=z['bc'].sum(-1)
    def raw_out(rr,validate=True):
        q,price,nom,sent,dep,bs,bd,af,bf,cost,sig=rr.T
        if validate:
            remain=BUD-z['prefix']-price;exps=np.where(remain>=168,nom,0);expb=((remain-vc[i,exps]>=168)&(z['wantB']>0))
            for a,b in [(sent,exps),(dep,exps*(v[i,exps]>0)),(sig,v[i,exps]),(bs,expb),(bd,2*(expb&vp)),(af,vc[i,exps]),(bf,expb*bfee),(cost,z['prefix']+af+bf+price)]:assert np.array_equal(a,b)
            assert (cost<=BUD).all() and (price[q<0]==0).all() and (q<=5).all()
        return 500*(y[i,dep]+(bd>0)*by)
    def cn(a):return [int((a>0).sum()),int((a==0).sum()),int((a<0).sum())]
    def stats(a,b,ix):
        d=(a-b)[ix];return bounds(d,grp[ix])
    def wit(a):return [[int(roots[k]),int(reg[k]),float(a[k])] for k in np.flatnonzero(a!=0)[:6]]
    def ci(v):return f'{v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]'
    allidx=np.ones(n,bool);result={};extra={};lines=['# V459｜两条研究路线的机制融合实验','','同一处境对两条真实轨迹做多时点事实/差分学习；冻结 V458 分配器，读后所提完整方案须亲自验证。字段的 ± 均以两任务平均外部后果 ×1000 表示，不是胜率；均值先在三个参数初始化上平均，再按同一批任务环境配对。区间为采集窗/分片区块95%重抽样，保留两规律相依；不包括训练初始化总体不确定性。','','| 场景 | 方法 | 问题数 | 各训练初值：读比封存 好/差 | 读−同费封存 | 整套−普通补练 | 实际步数 |','|---|---|---:|---|---:|---:|---:|']
    for s,sc in enumerate(('self','funded')):
        r=z['ref'][:,s]
        refs={name:np.stack([raw_out(r[:,j,k]) for k in range(2)],1) for j,name in enumerate(REF)}
        mask=r[:,0,0,0]>=0
        for j,name in enumerate(REF):assert np.array_equal(r[:,j,0,:2],r[:,j,1,:2])
        oldr=refs['old458'];orr=refs['ordinary']
        # Hindsight room at the same purchased question and price. Whole cost of B included.
        rows=r[:,0,1];cash=BUD-z['prefix']-rows[:,1];U=[]
        for a in range(4):
            sent=np.where(cash>=168,a,0);dep=sent*(v[i,sent]>0);bd=(z['wantB']>0)&vp&(cash-vc[i,sent]>=168)
            U.append(500*(y[i,dep]+bd*by))
        U=np.stack(U,1);room=mask&(U.max(-1)>oldr[:,1]);was_possible=(U[i[:,None],z['oldtab']]>oldr[:,1,None]).any(-1)
        assert np.array_equal(U[i,rows[:,2]],oldr[:,1])
        result[sc]=dict(n=n,asked=int(mask.sum()),positive_hindsight_room=int(room.sum()),outside_old_response_table=int((room&~was_possible).sum()),
            next_delta_mse_zero_copy=z['naive'][mask].mean(0).tolist() if mask.any() else [],ref={},checkpoints={})
        for j,name in enumerate(REF):
            vj=refs[name];dd=vj[:,0]-vj[:,1];result[sc]['ref'][name]=dict(asked=int((r[:,j,0,0]>=0).sum()),counts=cn(dd),reading=bounds(dd,grp),cost=float(r[:,j,0,9].mean()),
              whole=bounds(vj[:,0],grp),changed=int((r[:,j,0,2]!=r[:,j,1,2]).sum()),examples=wit(dd))
        for k,when in enumerate(('middle','final')):
            data={};methods={};act=z['act'][:,s,k]
            for j,mode in enumerate(MODES):
                ids=[j,j+3,j+6];Uall=[];pay=[];ms=[];allseed=[];changes=[]
                for seed,ia in zip(SEEDS,ids):
                    ars=act[:,ia];assert all(np.array_equal(ars[:,h,:2],r[:,0,0,:2]) for h in range(3))
                    assert all(np.array_equal(ars[~mask,h],r[~mask,0,0]) for h in range(3))
                    val=np.stack([raw_out(ars[:,h]) for h in range(3)],1);Uall.append(val);pay.append(ars[:,:,9]);d=val[:,0]-val[:,1];dg=val[:,0]-val[:,2]
                    newpos=(d>0)&(val[:,0]>oldr[:,1])&room&~was_possible
                    wt=z['wt'][:,k,ia];pl=z['predloss'][:,k,ia];shift=wt[:,1]-wt[:,0]
                    row=dict(seed=seed,counts=cn(d),changed_proposal=int((ars[:,0,2]!=ars[:,1,2]).sum()),changed_A=int((ars[:,0,4]!=ars[:,1,4]).sum()),
                        changed_any_deployment=int(((ars[:,0,4]!=ars[:,1,4])|(ars[:,0,6]!=ars[:,1,6])).sum()),whole=bounds(val[:,0],grp),reading=bounds(d,grp),
                        before_after_history=[float(wt[mask,0].mean()),float(wt[mask,1].mean())] if mask.any() else [],
                        trust_abs_shift=float(np.abs(shift[mask]).mean()) if mask.any() else None,
                        trust_up_down=[int((shift[mask]>.001).sum()),int((shift[mask]<-.001).sum())],fixed_trust_proposal_different=int((ars[:,0,2]!=ars[:,2,2]).sum()),
                        trust_only=cn(dg),outside_old_table_gains=int(newpos.sum()),outside_gaining_roots=np.unique(roots[newpos]).tolist(),
                        next_delta_mse_prior_after=pl[mask].mean(0).tolist() if mask.any() else [],examples=wit(d))
                    allseed.append(row)
                arr=np.stack(Uall,1);cost=np.stack(pay,1);u=arr.mean(1);dd=u[:,0]-u[:,1]
                methods[mode]=(u,cost.mean(1));data[mode]=dict(seeds=allseed,mean_all=bounds(u[:,0],grp),mean_reading=bounds(dd,grp),mean_spend=float(cost[:,:,0].mean()),
                    vs_ordinary=stats(u[:,0],orr[:,0],allidx),vs_old=stats(u[:,0],oldr[:,0],allidx),vs_fixed_trust=stats(u[:,0],u[:,2],allidx),
                    vs_old_decomposition=dict(added_reading=stats(dd,oldr[:,0]-oldr[:,1],allidx),sealed_prior=stats(u[:,1],oldr[:,1],allidx)),
                    vs_ordinary_decomposition=dict(added_reading=stats(dd,orr[:,0]-orr[:,1],allidx),sealed_prior=stats(u[:,1],orr[:,1],allidx)),
                    by_regime={str(vv):dict(n=int((reg==vv).sum()),reading=bounds(dd[reg==vv],grp[reg==vv]),vs_ordinary=stats(u[:,0],orr[:,0],reg==vv)) for vv in (0,1)})
                assert np.allclose((u[:,0]-oldr[:,0]),(dd-oldr[:,0]+oldr[:,1])+(u[:,1]-oldr[:,1]))
            comparisons={}
            for l,rr0 in [('fusion','facts'),('fusion','shuffle')]:
                x,c=methods[l];xx,cc=methods[rr0];comparisons[l+' - '+rr0]=dict(whole=stats(x[:,0],xx[:,0],allidx),added_reading=stats(x[:,0]-x[:,1],xx[:,0]-xx[:,1],allidx),steps=stats(c[:,0],cc[:,0],allidx),
                    within_seed_whole=[data[l]['seeds'][seed]['whole'][0]-data[rr0]['seeds'][seed]['whole'][0] for seed in range(3)])
            result[sc]['checkpoints'][when]=dict(methods=data,comparisons=comparisons)
            if when=='final':
                for nm in MODES:
                    aa=data[nm];label={'fusion':'正确成对差分','facts':'同量事实学习','shuffle':'同题打乱差分'}[nm]
                    counts=', '.join(f"{a['counts'][0]}/{a['counts'][2]}" for a in aa['seeds'])
                    lines.append(f"| {sc} | {label} | {mask.sum()} | {counts} | {ci(aa['mean_reading'])} | {ci(aa['vs_ordinary'])} | {aa['mean_spend']:.2f} |")
                for j,name in enumerate(REF):
                    aa=result[sc]['ref'][name];c=aa['counts'];vs=stats(refs[name][:,0],orr[:,0],allidx)
                    lines.append(f"| {sc} | {name} | {aa['asked']} | {c[0]}/{c[2]} (固定模型) | {ci(aa['reading'])} | {ci(vs)} | {aa['cost']:.2f} |")
    result['training']=p.rd(out/'training.json').copy();result['training'].pop('loss_windows');result['field']=p.rd(out/'field_done.json');result['field']['initial_public_obs_equal_unequal']=[int((z['same_initial_obs']==1).sum()),int((z['same_initial_obs']==0).sum())]
    for sc in ('self','funded'):
        u=result[sc]['checkpoints']['final']['comparisons'];lines+=['',f"{sc}：融合−同量事实 整套 {ci(u['fusion - facts']['whole'])}，读回执增量差 {ci(u['fusion - facts']['added_reading'])}；融合−打乱差分 整套 {ci(u['fusion - shuffle']['whole'])}，读回执增量差 {ci(u['fusion - shuffle']['added_reading'])}。"]
    lines+=['','self：冻结选题器可以不做。funded：在付得起的场景统一做一道题，用于观察机制，不是自主提问。普通补练有自己的选择，确认和行动权限同级。无论是否采用，均计真实试验和验证费用；32次普通应用在验证后才计分。','',
            '每条任务两种规律；三种子不是三倍任务数。此处测冻结方案在新根的决策；不是在全新游戏中连续训练达到目标所需的样本复杂度。','',
            '[完整结果（含各初始化与保持/切换）](results.json) · [训练与检查点](training.json) · [现场约定](source/PROTOCOL.md)']
    p.wr(out/'results.json',result);(out/'findings.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
if __name__=='__main__':summarize(Path(sys.argv[1]).resolve())
