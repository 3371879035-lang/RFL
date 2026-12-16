"""Human report renderer only; does not change any decision, grade, or test."""
from pathlib import Path
import json,hashlib
D=Path(__file__).resolve().parent
def rd(n):return json.loads((D/n).read_bytes())
def digest(n):return hashlib.sha256((D/n).read_bytes()).hexdigest()
cl=['指定转向：真读−打乱','A 选优：真读−封存','A 选优：真读−清空','A 净效用：真读−清空','A+B 净效用：真读−封存','B 净效用：真读−封存','撤回率：B−A','全体 B 撤回者部署增益','支持原案层撤回率：B−A','支持原案层 B 撤回者增益','支持非原案层撤回率：B−A','支持非原案层 B 撤回者增益','A 净效用：真读−封存（仅报告）']
glabels=['因果改判','2A 记忆价值/选优非劣','读回执价值','双向主动撤回']
labels={'read':'完整 v465','ordinary':'等预算普通补练','fixed':'校准最强单固定','static':'静态 T','clear':'清空记忆','inherit':'直接继承、不乘 T'}
def fmt(x,pp=False):
 if x is None:return '未定义'
 return f'{100*x:+.2f}pp' if pp else f'{x:+.6f}'
def main():
 a=rd('RESULTS.json')['audit'];c=a['causal'];s=a['stream'];cal=a['calibration'];l=rd('library.json');m=rd('model.json')
 lines=[]
 def add(t=''):lines.append(t)
 add('# v465 正式终验：单次开盲报告')
 add('');add('**总裁决：'+('通过' if a['formal_pass'] else '未通过')+'。** 四道因果门和两项端到端下界必须同时过线。没有用消融替代主方法，没有补根或重开。新口径是在 v464 诊断之后、v465 正式样本之前指定。')
 add('');add('## 正式因果：256个独立根 / 768个部署点')
 add('；'.join(t+'：'+('通过' if v else '未通过') for t,v in zip(glabels,c['gates']))+'。')
 add('');add('|正式量|点估计|同时单侧95%下界|');add('|---|---:|---:|')
 for i,n in enumerate(cl):
  pp=i in (0,1,2,6,8,10)
  add(f"|{n}|{fmt(c['points'][i],pp)}|{fmt(c['lower'][i],pp)}|")
 add('');add(f"转向命中：真读 {c['both_hits'][0]}/768，打乱 {c['both_hits'][1]}/768。A 唯一且超过等效带的赢家有 {c['n_unique_A']}/256 根；明确选优 真读/封存/清空 = {c['A_selected']['read']}/{c['A_selected']['sealed']}/{c['A_selected']['clear']}（各除以256）。A+B 以各根两后继等权，不含首遇。PP 采用百分点，效用用原始0–1单位。")
 add('');add('|首遇记忆方向|根数|A 撤回|B 撤回|');add('|---|---:|---:|---:|')
 for k,n in [('inc','支持轮换原案'),('other','支持非原案'),('none','没有明确主张')]:
  v=c['strata'][k];add(f"|{n}|{v['n']}|{v['wd_A']}|{v['wd_B']}|")
 add(f"条件增益按 B 已撤回者作分母；其余根记零时，全256根平均增益为 {fmt(c['actual_gain_all_B'])}。")
 add('具体轨迹（按根号第一例B撤回）：根 1690000000000000 记得规则2优于规则4，入场支持概率0.7832。首个新回执把它降至0.4404，读后立即撤回；第二个回执后为0.1393，最终部署规则4。预先封存后的32带均值分别为0.59375、0.81250，撤回而改部署的实际增益+0.21875。')
 add('');add('## 正式端到端：160条流×7遭遇')
 add('表内各格依次为 **原始部署效用 / 扣费净效用 / 总预约次数 / 总费用**；每次0.012，效用按遭遇平均，费用列为该组总和。')
 add('');add('|方法|总体（1120遭遇）|切换率0.225（560遭遇）|训练外0.40（560遭遇）|');add('|---|---:|---:|---:|')
 for n,name in labels.items():
  parts=[]
  for col in ('total','in_rate','out_rate'):
   v=s[col][n];parts.append(f"{v['raw']:.6f} / {v['net']:.6f} / {v['reservations']} / {v['cost']:.3f}")
  add('|'+name+'|'+'|'.join(parts)+'|')
 add('');add('|配对净差：完整方法减去|点差|同时单侧95%下界|判门|');add('|---|---:|---:|---|')
 for i,n in enumerate(['等预算普通补练','校准最强固定']):
  add(f"|{n}|{fmt(s['points'][i])}|{fmt(s['lower'][i])}|"+('通过' if s['gates'][i] else '未通过')+'|')
 add('完整方法胜过预注册两个参照，并不意味着所有部件分别最优。静态T与清空记忆臂的总体净效用点估计均略高于完整方法；清空比完整方法多花520次预约。这些消融不能替换主臂，也不支持宣称在线元滤波自身已经证明优于静态T。')
 add('');add('## 接线、拟合和独立 VOI 校验')
 add(f"新根产生 {len(l['grammar'])} 条规则，重复筛选后 {len(l['screen_indices'])} 条，最终 {len(m['rules'])} 个可部署策略（含空规则），固定策略索引 {m['fixed']}。实际策略条目：`{m['rules']}`；训练 64×7，真实相邻机制切换 {rd('training_design.json')['realized_switches']}/384。")
 add('4 个接线根检查空规则原生逐帧复现、非空规则快/完整端口一致与重复触发、句柄改名对应同一物理动作、封存零可见。')
 add('');add('|VOI 阶段|标定倍率|留出可达状态|预测毛收益|实际毛收益|偏差|');add('|---|---:|---:|---:|---:|---:|')
 for i,v in enumerate(cal['stages']):
  add(f"|{['首问','追问'][i]}|{cal['slopes'][i]:.5f}|{v['n']}|{v['estimated']:.6f}|{v['actual']:.6f}|{fmt(v['bias'])}|")
 add(f"旧版校准参考线：{'通过' if cal['passed'] else '未通过'}；合计预测平方误差标定前/后 {cal['sse'][0]:.6f}/{cal['sse'][1]:.6f}。本轮没有按这个留出结果重拟合，也未把它替换成正式验收指标。")
 add('');add('## 单次开盲凭据与边界')
 for n,timekey in [('formal_causal_seal.json','sealed_utc'),('formal_flow_seal.json','sealed_utc'),('formal_open.json','opened_utc')]:
  add(f"- {n}: {rd(n)[timekey]}；SHA-256 `{digest(n)}`")
 add(f"- lock.json：`{digest('lock.json')}`；RESULTS.json：`{digest('RESULTS.json')}`。")
 add(f"- 1888个部署点评分60,416组共同未来带，每组评全库。因果打乱共 {a['causal_audit'].get('shuffles',0)} 个，其中 {a['causal_audit'].get('self',0)} 个保留原位，未剔除。首遇96次仍无失败：因果 {a['causal_audit'].get('admission_cap_without_failure',0)} 根，流 {a['stream_audit'].get('admission_cap_without_failure',0)} 条，均保留。")
 add('- 两个比较族按 PROTOCOL.md 预注册：因果13项面板 t-Bonferroni，流上两项分层 Welch-Bonferroni；决策取交集。机器档另给全15项同时校正敏感性结果。对旧样本的指标修订不是对旧实验通过的证明。结果只限这个原生任务族、策略预算和转移分布。')
 add('');add('## 文件与独立复核')
 add('- [PROTOCOL.md](PROTOCOL.md)、[METHOD.md](METHOD.md)、[RESULTS.json](RESULTS.json)、[audit465.py](audit465.py)。机器包含全部逐带原始结果、逐次部署、拟合物、主指标/分层/消融及日志哈希；原始读前链另存为 *.jsonl。')
 add('- env465/fit465/agent465/engine465/calibrate465/main465：物理、拟合、控制器、采样分叉、独立标定与封存；analysis465.py：预注册统计。manifest.json、preflight.json、lock.json、两份 seal 与 formal_open.json 追溯正式时间顺序。')
 add('- 本目录下运行 `D:\强化反馈学习\.venv-v09\Scripts\python.exe -B audit465.py` 可独立核验，不开新带。render465.py 仅负责呈现。')
 (D/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
if __name__=='__main__':main()

