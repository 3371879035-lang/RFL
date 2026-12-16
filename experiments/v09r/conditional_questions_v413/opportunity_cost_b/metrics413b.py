from bcost import *
from results413 import pay,predscore
from collections import defaultdict
L={'v411':'原 V411 边做边学','active':'只算给后局的信息，必选一局试','forced':'计入本局代价，但必选一局试','net':'计入本局代价，允许不转票','no_read':'同样计代价、同票，但不读传来的结果','uniform':'同一转票时机，随机选局、读结果','price':'只算本局价值、可不转票，照常读结果'}
def go(out):
 run=read(out/'exit.json');aud=read(out/'audit.json');F={n:{p:Counter() for p in ('all','query','target','rest')} for n in ARMS};mech=Counter();roots=Counter();by={};PRED=defaultdict(Counter);events=[]
 for src in aud['by_source']:
  i=src['i'];roots.update(src['counts']);sums=Counter()
  for dp in sorted((out/'capture'/str(i)).glob('*_blind')):
   for k in 'UT':
    rs=read(dp/(k+'_cases.json'));bl=read(dp/(k+'_blocks.json'));role={}
    for B in bl:
     tn,tj=B['target'];p=B['plan'];ix=p['indices'];z=ix['net'];tr=rs[tn];role[tn]='target'
     for n,j in B['offers']:role[n]='query'
     x=tr['last']['net'];y=tr['last']['no_read'];v=pay(tr,tr['final']['net']);u=pay(tr,tr['final']['no_read']);dv=v-u
     mech.update(blocks=1,offered=len(B['offers']),enabled=z>=0,declined=z<0,forced_diff_information=ix['forced']!=ix['active'],net_diff_information=z!=ix['active'],net_diff_price=z!=ix['price'],net_target_diff_price=x!=tr['last']['price'],net_final_diff_price=tr['final']['net']!=tr['final']['price'],net_read_changes_target=x!=y,net_read_changes_whole=tr['final']['net']!=tr['final']['no_read'],net_read_better=dv>0,net_read_worse=dv<0,net_read_tied=dv==0,net_read_gain=dv,net_enabled_info_positive=z>=0 and p['criteria'][z][0]>1e-12)
     if z>=0:
      n,j=B['offers'][z];mech['net_paid_different_from_default']+=int(rs[n]['b0']!=j);mech['paid_goal_flip']+=int(B['obs']['net'][2]!=0)
     if x!=y:
      events.append(dict(source=i,track=k,wave=dp.name,target=tr['rt'],program=B['program'],paid=B['obs']['net'],w=B['w']['net'],target_default=tr['opts'][tr['b0']],default_receipt=tr['third']['y'][str(tr['b0'])],candidate_receipt=tr['third']['y'][str(tj)],with_read=v,without_read=u))
     for arm,w in B['w'].items():
      m=predscore(B['target_f'][0],tr,tj,w);PRED[arm].update(m);PRED[arm]['n']+=1
    for n,r in enumerate(rs):
     if 'q' not in r:continue
     a=role.get(n,'rest')
     for arm in ARMS:
      j=r['final'][arm];v=pay(r,j);g=pay(r,j,2);m=dict(n=1,v=v,g=g,good=v>0,bad=v<0,neutral_kept=j>=0 and v==0,kept=j>=0)
      F[arm]['all'].update(m);F[arm][a].update(m);sums[arm]+=v
  by[str(i)]=dict(sums)
 comp={}
 for n in ARMS:
  ds=[s['net']-s[n] for s in by.values()];g=roots['eligible'];comp[n]=dict(per=(F['net']['all']['v']-F[n]['all']['v'])/g,query=F['net']['query']['v']-F[n]['query']['v'],target=F['net']['target']['v']-F[n]['target']['v'],higher=sum(z>0 for z in ds),lower=sum(z<0 for z in ds),same=sum(z==0 for z in ds))
 cost={a:{k:sum(z['cost'][a][k] for z in aud['by_source']) for k in aud['by_source'][0]['cost'][a]} for a in ARMS}
 dump(out/'metrics.json',dict(counts=roots,mechanism=mech,flow=F,net_minus=comp,cost=cost,source_totals=by,changed_examples=events,forecast={n:{k:v/x['n'] for k,v in x.items() if k!='n'} for n,x in PRED.items()}))
 if out.name!='blind1':return
 g=roots['eligible'];b=mech['blocks'];R=['# V413b｜实验的机会成本','',f"这次验证是根据 V413 结果提出的，但使用另一批事前固定的新任务，不在前一批上宣布改进。冻结原有 8,599 参数的预测器，只改如何选实试：预计给下一局带来的决策价值，加上为它让出本局原试验所付的净代价（本局收益可以为正也可以为负）。如果没有正的预期净值，保留通常的本局实试；不是让对照少学习。", '',
  f"八个来源、两条模拟任务线，{roots['ordinary']:,} 个首局、{g:,} 个可调查失败、{b} 个完整匹配，{mech['offered']} 个真实候选局面。各组各用 {cost['net']['tickets']:,} 张票，锁定后在八个独立扰动检验。盲测用时 {run['wall']/60:.2f} 分钟。", '',
  '|策略|每失败平均净效用|终局目标变化/失败|留用有益 / 有害|普通+诊断环境步/失败|','|---|---:|---:|---:|---:|']
 for n in ('v411','active','forced','net','no_read','uniform','price'):
  d=F[n]['all'];cc=cost[n];R.append(f"|{L[n]}|{d['v']/g:+.6f}|{d['g']/g:+.6f}|{d['good']} / {d['bad']}|{(cc['ordinary_steps']+cc['paid_steps'])/g:.2f}|")
 R+=['','## 收益究竟来自哪里','', '|完整修正减对照|每失败平均差|试验局累计差|后来目标局累计差|来源正/负/同|','|---|---:|---:|---:|---:|']
 for n in ('active','v411','no_read','uniform','price','forced'):
  d=comp[n];R.append(f"|{L[n]}|{d['per']:+.6f}|{d['query']:+.3f}|{d['target']:+.3f}|{d['higher']}/{d['lower']}/{d['same']}|")
 R+=['',f"允许不转票：{mech['enabled']} 次选中一局传回反馈，{mech['declined']} 次没有转票，仍在本局做原实试；选中的 {mech['enabled']} 次里有 {mech['net_paid_different_from_default']} 次真正改变该局测试动作。相比仅按本局价值择试，选局/不试决定不同 {mech['net_diff_price']} 次，后来目标局的购票选择不同 {mech['net_target_diff_price']} 次，最后留下的整条操作不同 {mech['net_final_diff_price']} 次。", '',
  f"与同票同选择但不读实试相比，目标购票改变 {mech['net_read_changes_target']} 次，最后留下的整条操作改变 {mech['net_read_changes_whole']} 次。独立复核：{mech['net_read_better']} 好、{mech['net_read_worse']} 差、{mech['net_read_tied']} 同，累计差 {mech['net_read_gain']:+.3f}。不能把选局本身的收益归给跨局学习。", '',
  '这里的权重只表达对两个预测器的相对信任；它不是致因概率。学习输入来自实际试错，目标不是拟合人写的故障原因。两轮均未更改底层控制器，也没有证明陌生任务迁移。原始轨迹、先行协议、全部组别和审计保留。']
 (H/'RESULTS.md').write_text('\n'.join(R)+'\n',encoding='utf8')
if __name__=='__main__':go(H/sys.argv[1])

