"""Post-result description and diagnostic of stored choices; no environment calls."""
import gzip
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
NAMES={'contextual':'条件选择','continuous':'连续条件','stochastic':'稳定随机','delayed':'两步延迟',
       'rule_reversal':'整体变规则','goal_reversal':'变目标','hidden_context':'关键条件不可见',
       'localized_reversal':'局部变规则','stochastic_reversal':'随机变规则','nuisance_shift':'干扰坐标平移'}
WINDOWS={'first32':(0,32),'middle32':(32,64),'post_early32':(64,96),'last32':(96,128),'all':(0,128)}


def main():
    contract=json.loads((HERE/'contract.json').read_text(encoding='utf-8'))
    summary=json.loads((HERE/'run1/result.json').read_text(encoding='utf-8'))
    audit=json.loads((HERE/'run1/stored_review.json').read_text(encoding='utf-8'))
    model=json.loads((HERE/'run1/model.json').read_text(encoding='utf-8'))
    diagnostics={}; records=0; worst=0.
    for task in ('delayed','rule_reversal','nuisance_shift'):
        diagnostics[task]={}
        for variant in contract['variants'][:-1]:
            by_window={w:[] for w in WINDOWS}
            for seed in contract['seeds']:
                folder=HERE/'run1'/f'{task}_{seed}'
                run=json.loads((folder/f'{variant}.json').read_text(encoding='utf-8'))
                rows=[]
                with gzip.open(folder/f'{variant}.jsonl.gz','rt',encoding='utf-8') as f:
                    for line in f:
                        r=json.loads(line); a=np.array(r['detail']['allocation'])
                        if variant!='v235_age': a=a[r['event']['action']]
                        rows.append((r['episode'],a)); records+=1
                for w,(lo,hi) in WINDOWS.items():
                    mean=np.mean([a for ep,a in rows if lo<=ep<hi],axis=0)
                    worst=max(worst,float(np.max(np.abs(mean-run['allocation'][w]))))
                    by_window[w].append(mean)
            diagnostics[task][variant]={}
            for w,rows in by_window.items():
                a=np.mean(rows,axis=0).reshape(7,3)
                diagnostics[task][variant][w]=dict(age_mass=a.sum(0).tolist(),scope_mass=a.sum(1).tolist())
    assert worst<1e-6
    output=dict(post_result_diagnostic=True,new_environment_calls=0,parameter_updates=0,
                raw_records_read=records,aggregate_allocation_max_difference=worst,
                age_order=[4,32,128],scope_order=['full','none','context','stage','past_action','nuisance_1','nuisance_2'],
                actual_selected_action_average=diagnostics,
                limit='Weights describe actual action histories; they do not identify the unique cause of return differences.')
    with (HERE/'run1/diagnostics.json').open('x',encoding='utf-8',newline='\n') as f:
        json.dump(output,f,ensure_ascii=False,indent=2); f.write('\n')

    s=summary['summary']
    lines=['# V238 结果：实际反馈驱动的预测分歧检索','',
      '2026-11-15。先写数学模型、冻结程序与有限合同，再运行一次新种子矩阵。旧源文件、旧结果和未提交修改未改；本轮没有训练参数，也没有恢复自动任务。','',
      '## 1. 判断','',
      '**新方法在规则变化后的部分窗口有作用，但尚未解决一般经验迁移，不能替换旧时效强对照。**',
      '- 整体规则变化后的32回合：V237 55.86% → V238 62.11%，+6.25个百分点，种子3正4平1负；旧时效61.72%，新方法只高0.39点且3正5负，不能称稳定超越。',
      '- 同窗口，V238 对纯全局误差利用 +15.625点（7正1平），对检索键错位 +3.515625点（5正2平1负）。局部变规则和随机变规则中，正确关联也比错位好3.90625和4.6875点，各5正2平1负。支持本批变化任务中保留条件—验证关联有作用，不是所有任务都有效。',
      '- 两步任务全程：V237 63.38% → V238 65.33%，+1.953125点（5正1平2负）；但旧时效69.82%，V238落后4.4921875点，8个种子全部落后。纯全局65.43%、错位65.14%，与V238接近；这一任务没有证明新检索更强。',
      '- 干扰坐标平移后32回合：V238 78.52%，V237与旧时效均79.30%。没有得到预期的更好迁移，负结果保留。',
      '- 全部任务的冷启动、变化早期、末段和全程见下表；不能把一个窗口的收益写成普遍学得更快。','',
      '## 2. 实际改变与没有改变的部分','',
      '新增冻结的候选对比投影 C=I−1e_r^T，把21个候选的联合预测差作为检索键；每条键在对应真实反馈到来前保存。后续以实际验证误差选择历史的参考力度，不把历史结果直接当当前答案。当前查询和规划后继均重新计算当前键。',
      '相对误差减参考本身因softmax平移不变而不改变选择；有效结构改动是检索表示。事实转移候选、规划深度、探索、共享公式不改。没有新增审批门槛、硬拒绝、回退策略或参数优化。',
      f'本版共{model["parameters"]}个冻结参数（{model["nonzero_parameters"]}个非零）；权重SHA256：`{model["weights_sha256"]}`。增加的是明确的21×21投影，不是扩大训练网络。','',
      '## 3. 全部真实在线对照','',
      '每格为8个新种子均值，单位%。6组同任务/种子/动作随机数、各128回合并持续保存历史。总计480条运行、61,440回合、67,584个真实动作。回合不当成独立推断单位；这是在线成功率，不是独立终态评估。',
      '“关闭误差利用”保留事实库及全部验证记录，但不让误差影响候选分配，是消融；不是纯RL。旧时效强对照也使用实际反馈，不能把两组差值叫作有反馈对无反馈。','']
    labels={'first32':'前32回合','middle32':'第32—63回合','post_early32':'第64—95回合（变化任务的变化早期）','last32':'末32回合','all':'全部128回合'}
    for w,label in labels.items():
        lines += ['### '+label,'','|任务|旧时效强对照|V237原始坐标|只全局共享|V238预测分歧|检索键错位|关闭误差利用|',
                  '|---|---:|---:|---:|---:|---:|---:|']
        for task in contract['tasks']:
            lines.append('|'+NAMES[task]+'|'+'|'.join(f'{s[task][v][w]*100:.2f}' for v in contract['variants'])+'|')
        lines.append('')
    lines += ['## 4. 从保存的实际选择中看到的断点（事后诊断，不是新实验）','']
    a=diagnostics['nuisance_shift']['profile_transfer']
    for w,label in [('middle32','平移前32回合'),('post_early32','平移后32回合'),('last32','末32回合')]:
        scope=a[w]['scope_mass']
        lines.append(f'- {label}：只按任务条件检索的候选平均权重{scope[2]*100:.2f}%；只按两个干扰坐标检索的候选合计{sum(scope[5:])*100:.2f}%；完整坐标候选{scope[0]*100:.2f}%。')
    lines += ['',
      '这个环境的结果规则不依赖两维干扰坐标，但联合分数还要评价后继观测是否预测得准。坐标平移后，知道新干扰坐标有助于降低联合预测误差，却未必改善动作选择。因此，“更会描述环境”与“更会判断哪些经验能帮助当前行动”仍可能错位。上述权重变化是实测，认为它解释了部分收益受限是待检验推断，尚不是唯一因果解释。',
      '这也说明单纯换检索距离不够：当前表示仍由联合均值构成，干扰预测与行动相关后果没有分开；相同均值也可能掩盖不同的风险分布。',
      '下一优先数学问题应是把“任务后果的可迁移部分”和“后继观测的条件变化”分开建模，再用实际执行评价其对动作选择的作用。不是继续添加防御门禁、扩大参数或单纯拉长训练。当前仍保留已测较强的旧时效程序，不把V238宣布为新通用默认。','',
      '## 5. 计算成本','',
      '|任务|旧时效平均秒/128回合|V237平均秒|V238平均秒|',
      '|---|---:|---:|---:|']
    for task in contract['tasks']:
        lines.append('|'+NAMES[task]+'|'+'|'.join(f'{s[task][v]["wall_seconds"]:.4f}' for v in ('v235_age','v237_shared','profile_transfer'))+'|')
    ratio=s['delayed']['profile_transfer']['wall_seconds']/s['delayed']['v235_age']['wall_seconds']
    lines += ['',f'两步任务新方法耗时约为旧时效的{ratio:.2f}倍。计时包含本地序列化、4进程资源竞争，不是生产推理吞吐基准，但额外查询表示/历史比较成本是真实的；不能只报成功率而忽略成本。',
      f'主矩阵内部耗时{summary["elapsed_seconds"]:.3f}秒，外层46.562秒，小于事前900秒预算。','',
      '## 6. 运行与复核','',
      '- 6个新定向测试首次通过；涵盖代数不变性、反馈可提高/降低候选权重、事前键只存一次、独立NumPy当前/后继计算、权重保存重载。测试中17条人工构造事实与1次重复插入检查不计入环境交互。',
      '- 新矩阵首次exit 0；无失败重跑、效果调参或事后择种子。',
      f'- 独立NumPy存档复核首次exit 0：读取{audit["actual_records_read"]:,}条实际记录，重建{audit["episodes_rebuilt"]:,}个回合、{audit["joint_events_reconstructed"]:,}条联合验证分数和{audit["pre_event_profiles_reconstructed"]:,}条事前检索键；最大数值差{max(audit["max_numerical_differences"].values()):.3g}。不执行环境、不训练参数。',
      '- 所有运行权重前后同，13个声明输入源码/合同等前后SHA相同；不是全仓库审计。完整后继Q的独立复算在定向测试中完成，存档复核不冒充每条轨迹的完整独立执行复现。',
      f'- 事后选择诊断又只读了{records:,}条既存记录；平均权重与运行汇总最大差{worst:.3g}，环境调用0。',
      '- 本地阶段研究；没有比较训练后的RL，没有追逐地图训练，没有独立科学确认或一般因果归因资格。','',
      '## 7. 入口','',
      '- 数学：`MATH.md`；冻结实现：`program.py`；固定预算/种子/控制：`contract.json`。',
      '- 原始逐动作记录、逐种子结果：`run1/<task>_<seed>/`；汇总：`run1/result.json`。',
      '- 全部成对差与存档复核：`run1/stored_review.json`；事后权重诊断：`run1/diagnostics.json`。',
      '- 首次执行回执：`unit1/exit.json`、`native_exit.json`、`review_exit.json`。']
    with (HERE/'RESULTS.md').open('x',encoding='utf-8',newline='\n') as f:
        f.write('\n'.join(lines)+'\n')
    print(json.dumps(dict(report=str(HERE/'RESULTS.md'),diagnostic_records=records,aggregate_max_error=worst,
                          new_environment_calls=0,parameter_updates=0)))


if __name__=='__main__':
    main()
