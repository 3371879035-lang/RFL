from common437b import *
def ci(x,dp=5):return '未测' if x is None else (f'{x[0]:+.{dp}f} [{x[1]:+.{dp}f}, {x[2]:+.{dp}f}]')
def slash(x):return '/'.join(str(v) for v in x)
def main():
 s=rd(HERE/'result.json');a=s['arms'];c=s['comparisons'];cal=s['calibration'];n=s['n'];m={'old':'原选择＋原读法','read_only':'原选择＋校准读法','read_and_choose':'校准读法＋重选','masked':'相同新选择，遮住读数','ordinary':'从开头普通整套补练'};cc=c['read_only__old'];o=c['read_and_choose__ordinary']
 with gzip.open(HERE/'per_case.json.gz','rb') as f:rr=json.load(f)
 parts={}
 for x,y,tag in [('read_only','old','old'),('read_and_choose','masked','read_and_choose')]:
  data={}
  for fam in ['wait','switch','whole']:
   rel=[r for r in rr if r['arms'][tag]['mode']==fam];v=[r['arms'][x]['net']-r['arms'][y]['net'] for r in rel if r['arms'][x]['act']!=r['arms'][y]['act']];data[fam]=dict(n=len(rel),better=sum(t>1e-13 for t in v),worse=sum(t< -1e-13 for t in v),flat=sum(abs(t)<1e-13 for t in v))
  parts[x+'__'+y]=data
 if not (HERE/'by_route.json').exists():wr(HERE/'by_route.json',parts)
 lines=['# V437b｜让后来的实践，决定眼前的信号值得信多少','',f"这是在V437负结果之后另立的一次验证，不与前次结果合池。新的{n}案来自{s['roots']}个不同起点，与此前现场及全部历史库无交集。全部是在原法和候选连续两次打平后入组。提名后仍有独立整套实试，留用冻结后另做48次配对验证。",'','## 修了什么','',f"不删除读数，也不写死哪种局面该信。将等来的信息拆为“哪边仍在运行”和“两边都在时，公开传感量的具体变化”。用此前校准库中{cal['eligible_calibration_roots']}个确实出现可等待条件的不同起点、{cal['samples']}份实测读数，按其对同根另外28次完整方案结局的预测损失选权重。学得α={cal['alpha']}、β={cal['beta']}：在这个库里，单单哪边仍在运行不应作为跨扰动的独立加权理由；细节按四分之一的原条件似然与公共分布混合。不是说终止没有信息，也不是“因果概率是25%”。五组都有原失败和两次打平的共同历史；从头普通补练不支付也不接收额外诊断前缀。",'','## 什么改善了，什么没有','',f"主比较保持所做实验不变（{s['oldwait']}案等待，其余练整套）。同样事实，校准读法的方向预测损失比原读法减少 {ci(cc['diag_loss_gain'])}；整套实试后减少 {ci(cc['final_loss_gain'])}。最终决定在{cc['changed_act']}案不同，独立后果更好/更差/相同 {slash(cc['help_hurt_equal'])}。净差改善 {ci(cc['net'])}，仍不能说这种读法单独带来稳定总体收益。",'','|方法|等／换／练|后续平均净收益|每案实付步数|方向预测损失（进一步试验后→整套实试后）|','|---|---|---:|---:|---|']
 for k,t in m.items():
  z=a[k];f=z['routes'];lines.append(f"|{t}|{slash([f.get(n,0) for n in ('wait','switch','whole')])}|{z['net']:+.5f}|{z['steps']:.2f}|{z['diag']:.5f} → {z['final']:.5f}|")
 lines+=['','|配对比较（前者减后者）|净收益差，按起点95%描述区间|步数差|判断损失减少|行动更好/坏/平|','|---|---|---|---|---|']
 for k,z in c.items():
  x,y=k.split('__');lines.append(f"|{m[x]} 对 {m[y]}|{ci(z['net'])}|{ci(z['steps'],2)}|{ci(z['diag_loss_gain'])}|{slash(z['help_hurt_equal'])}|")
 z=parts['read_and_choose__masked'];lines+=['',f"校准重选后，试验问题改变 {c['read_and_choose__old']['changed_q']} 案；自选切换到另一局部动作仍是0。重选路线看到真实回执 vs 遮掉：整套实践子集（{z['whole']['n']}案）改变决定后更好/差/平为 {slash([z['whole'][v] for v in ('better','worse','flat')])}，等待子集（{z['wait']['n']}案）为 {slash([z['wait'][v] for v in ('better','worse','flat')])}。不能把整套实践带来的改进记成‘等待观察胜出’。相比从头补练，净差 {ci(o['net'])}，却多用 {ci(o['steps'],2)} 步/案。下一件优先研究在花第一段诊断成本之前是否值得开诊断，而不是调低采纳门槛或强迫模型选择每一类动作。",'','## 有益与有害的个案各留一个','']
 for sign in [1,-1]:
  rs=[r for r in rr if (r['arms']['read_only']['net']-r['arms']['old']['net'])*sign>1e-13];r=min(rs,key=lambda x:(x['root'],str(x['source']))) if rs else None
  if r:
   old,adj=r['arms']['old'],r['arms']['read_only'];names=['原法','甲','乙','甲乙'];lines.append(f"- 起点 {r['root']}，同一问题编号 {old['q']}。原读法留{names[old['act']]}，后48次[新增目标,新增损失]合计 {[round(old[v]*48) for v in ['g','l']]}；校准读法留{names[adj['act']]}，合计 {[round(adj[v]*48) for v in ['g','l']]}。")
 lines+=['','[事前协议与校准公式](PROTOCOL.md) · [历史校准网格](strength.json) · [全量结果](result.json) · [按实际选择区分反馈来源](by_route.json) · [逐案记录](per_case.json.gz) · [主试及其限制](../RESULT.md)']
 ref=rd(HERE/'same_cost_ordinary.json');lines+=['',f"仅改读法、不开新选择 vs 从头普通补练：付费步数差 {ci(ref['steps'],2)}，后续净差 {ci(ref['net'])}。这是相近费用下的直接比较；同样不支持宣称已胜过普通练习。[这组配对数据](same_cost_ordinary.json)。"]
 (HERE/'RESULT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
if __name__=='__main__':main()

