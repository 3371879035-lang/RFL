"""Render only audited records. Does not run any physics or change training."""
from pathlib import Path
import json
D=Path(__file__).resolve().parent
r=json.loads((D/'RESULTS.json').read_bytes());s=r['learning_speed'];m=r['mechanism'];n=m['natural'];f=m['public_failure'];tr=r['formal_training'];out=[]
def add(x=''):out.append(x)
def fmt(v,scale=1):return '不可估' if v is None else f'{v*scale:.5f}'
def ci(z,scale=1):return f"{fmt(z['point'],scale)} [{fmt(z['lo'],scale)}, {fmt(z['hi'],scale)}]"
add('# v467 正式单次开盲报告');add();add('开发门通过，正式训练、两套独立盲测和文件级独立审计均已完成。**机制总验收：'+('通过' if m['passed'] else '未过')+'；学习优势总验收：'+('通过' if s['all_pass'] else '未过')+'。** 下面的过线指整个预注册区间在有利方向；预测、读回执、撤回、学得快不相互替代。')
add();add('## 首案、训练与隔离');add('|开发轮次|首改局部修复根/96（回执/384）|修复且二提改变的根|二提改变次数/384|改变率单侧95%下界|动作方向最高占比|');add('|---|---:|---:|---:|---:|---:|')
for i,g in enumerate(r['development']):add(f"|{i}|{g['local_roots']}（{g['local_receipts']}）|{g['local_changed_roots']}|{g['changed_receipts']}|{100*g['disagreement_lower']:.2f}%|{100*g['modal']:.2f}%|")
add('开发门和阈值先于开发探针。首次未达8根门；改为跨自然机制流按公开终局分层采样，增加同带对比并提高双失对照的差分损失权重，再用另一组96个新根确认。没有移动门槛，也没有接触正式根。4根原生接线均通过。')
add(f"两网各 {tr['params']:,} 个参数；联合正式训练 {tr['seconds']:.2f} 秒，中点 {tr['mid']['seconds']:.2f} 秒；{tr['roots']:,} 个新根，同一批原生数据每臂等价 {tr['steps_per_arm']:,} 步、{tr['updates_per_arm']:,} 次梯度更新。两个短训的样本和费用也对两臂相等（不计入30分钟）。实际物理带共享一次采样，不把其数目翻倍声称为独立信息。终点唯一主模型；两臂均可在各自的正式流内进行同样的在线梯度与记忆更新。")
add(f"正式训练公开入组终局码0/1/2/3计数：{tr['classes']}。每组25个对比方案（含不改），平均覆盖 {tr['mean_time_action_cells']:.2f} 个时段×动作单元。{tr['groups_with_nonzero_delta']}/{tr['contrast_groups']} 组有至少一个非零分事件变化。公共反馈为终局两个标志+联合达标、逐帧公开状态和动作；机制身份仅供环境造题。")
add();add('## 机制盲测');add(f"未筛选 {n['roots']} 根；其中初始公开失败 {f['roots']} 根。正值有利。两栏合为16项比较族，括号为根配对的同时双侧95% Bonferroni-t区间。不删零触发或无主张根；条件量以实际机会作分母。")
labels=[('brier_integrity','完整性 Brier 改善',1),('brier_timeliness','及时性 Brier 改善',1),('brier_both','双达标 Brier 改善',1),('verified_vs_sealed','新带核实上游组合：真读−封存（pp）',100),('verified_vs_shuffle','新带核实上游组合：真读−打乱（pp）',100),('withdraw_local_BminusA','局部主张撤回 B−A（pp，按全部根×两项目标）',100),('withdraw_policy_BminusA','整策撤回 B−A（pp，按全部根）',100),('benefit_after_B_withdraw','B整策撤回后的实际配对效用增益',1)]
add('|预注册指标|未筛选|公开失败触发|');add('|---|---:|---:|')
for k,l,scale in labels:add(f"|{l}|{ci(n['metrics'][k],scale)}|{ci(f['metrics'][k],scale)}|")
for name,v in [('未筛选',n),('公开失败',f)]:
 c=v['counts'];add();add(f"**{name}。** 分别有 {c['real_partial_trials']}/{c['purchased_trials']} 张回执实现真实局部修复（{c['roots_with_local_repair']} 根）。从相同首案分叉，整个同题试验包对三臂同费。每个真实局部修复试验分配4张新带，未改查也占分母；独立新带上的严格四臂成功数（真读/封存/打乱）为 "+'/'.join(str(c.get('fresh_successes_'+a,0)) for a in ('true','sealed','shuffle'))+f"，分母各 {4*c['real_partial_trials']}。二提改变 {c['changed_executable_vs_shuffle']}/{c['purchased_trials']} 并不等同于改对。")
 add('三路原始 Brier（完整/及时/双达标）：RFL '+', '.join(fmt(x) for x in v['brier_rfl'])+'；独立频率基线 '+', '.join(fmt(x) for x in v['brier_frequency'])+'。')
 add(f"局部/整策成立的源主张 {c['source_local_claims']}/{c['source_whole_claims']}；A局部/整策撤回 {c['A_local_revocations']}/{c['A_whole_revocations']}，B为 {c['B_local_revocations']}/{c['B_whole_revocations']}。B撤回局部且初始整策已获采用的 {v['withdraw_local_actual_n']} 根，实际部署相对保留旧策净效用差（描述量，未扣物理步数）{fmt(v['withdraw_local_actual_gain'])}。撤回局部主张不等于替换整个策略。")
add('正的 Brier 差只表明公开轨迹有预测力，不证明模型已找到原因。严格链需组合中两条不同条款实际依次触发，单改仅修一项，另一个单改也不能双达标，组合才能双达标。罕见/零不一致时簇线性化区间可能退化为零宽；不能解释为总体效应确定等于零。')
add();add('## 学习速度盲测');add('128条独立配对流，每条每臂8×112=896个真实交互步；相同扰动与动作权限，不强迫两个自适应策略产生相同轨迹。第5块开始切换机制。差=普通−RFL，正值有利；三项同时双侧95%区间。');add('|指标|RFL|普通在线|配对差 [同时区间]|');add('|---|---:|---:|---:|')
for k,l,field,scale in [('restricted_steps','第三个连续达标检查点（截尾步数）','avg_steps',1),('early_failures','前224步失败回合/流','avg_early_failures',1),('same_error_per_opportunity','换局后同类错误复发（%，差为pp）','recurrence_rate',100)]:add(f"|{l}|{fmt(s['rfl'][field],scale)}|{fmt(s['ordinary'][field],scale)}|{ci(s['metrics'][k],scale)}|")
for lab,k in [('RFL','rfl'),('普通在线','ordinary')]:
 u=s[k];add(f"{lab}：连续三点达标 {u['reached']}/128（未达标者按896步）；前期失败/已完回合 {u['early_failed']}/{u['early_completed']}；复发/公开机会 {u['recurrences']}/{u['opportunities']}；在线更新 {u['updates']} 次，实际物理步 {u['physical_steps']}。")
add();add('## 复核与边界');add('新目录内从阶段0到两套盲测均采用单独根块。开盲前封存全部部署；独立审计不导入神经模型或物理引擎，逐根重算主指标、门槛、区间、主动撤回、根序列、承诺哈希和文件顺序。它验证本地记录一致性，不是第三方远程盲化。没有用第二次打开未来、补根、挑中点或更换对照来补救结果。')
add('UTC 时间依序为：预训练冻结 / 开训 / 中点 / 终点 / 正式锁 / 两套部署封存 / 统一开盲 / 评分封存：'+ ' → '.join(r['audit']['utc'])+'。')
add('方法与根清单：DEV.md、PROTOCOL.md、METHOD.md、pretrain.json、lock.json。源码：native467.py、brain467.py、train467.py、trials467.py、dev467.py、run467.py、audit467.py、report467.py。保留两个版本的短训探针与权重、正式中点/终点双模型、独立频率校准、两套完整 decisions/grades JSON 和 seal/open/finish 承诺链。RESULTS.json 给出未舍入值和文件 SHA-256。')
add('仅重算：在本目录使用指定 .venv-v09 的 python.exe -B audit467.py，不会打开未来或重训。')
with (D/'README.md').open('x',encoding='utf8') as dst:dst.write('\n\n'.join(out).replace('|\n\n|','|\n|')+'\n')

