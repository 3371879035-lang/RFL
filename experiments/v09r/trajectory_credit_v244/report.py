"""Render the completed, fixed V244 comparison; no learner/world execution."""
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8-sig"))


def link(label, name):
    return f"[{label}]({(ROOT / name).as_posix()})"


def main():
    contract = read("contract.json")
    result = read("run1/result.json")
    review = read("run1/stored_review.json")
    diagnostic = read("run1/diagnostic.json")
    model = read("run1/model.json")
    inputs = read("run1/inputs.json")
    current_match = {
        path: hashlib.sha256(Path(path).read_bytes()).hexdigest() == expected
        for path, expected in inputs.items()
    }
    receipts = {
        name: read(f"{name}/exit.json")
        for name in ["unit1", "unit2_directed", "capture1", "review1", "diagnostic1"]
    }
    names = {
        "v235_age": "V235 旧时效强对照",
        "v241_outcome": "V241 条件先验",
        "v243_mean": "V243 上一版",
        "episode_step": "终止时结算单步误差",
        "episode_path": "V244 真实轨迹回传",
    }
    tasks = {
        "delayed": "两步延迟反馈",
        "rule_reversal": "规则反转",
        "stochastic_reversal": "随机结果下的规则反转",
        "nuisance_shift": "无关观测变化",
    }
    windows = ["first32", "middle32", "post_early32", "last32", "all"]
    window_names = {
        "first32": "1–32",
        "middle32": "33–64",
        "post_early32": "65–96",
        "last32": "97–128",
        "all": "全部128",
    }
    lines = [
        "# V244 实测结果：真实轨迹信用追回部分多步损失",
        "",
        "2026-11-15。先数学推理，再实现、固定一次新种子对照，最后用存储记录复算。神经参数未训练、旧代码和失败结果未修改。",
        "",
        "## 结论",
        "",
        "**局部修正有效，但不是整体问题已经解决。** 两步任务全128回合成功率由V243的65.04%升至67.29%（+2.25个百分点，8个种子均提高）；比同样等待终止、同样回合质量归一化但不回传后续误差的严格对照提高2.05个百分点（7提高、1持平）。因此本批收益不只是延迟结算造成。",
        "",
        "然而前32回合仍是44.92%，没有提高。V244与V241的67.38%基本接近，在1024回合中还少成功1次；仍低于原封不动的旧时效强对照73.54%。本次主要追回上一版的多步退步，不能称全面超过原方法。",
        "",
        "三个单步任务中，两个新分支各自与V243在全部24个task/seed组合上，动作、结果和动作概率完全一致（最大概率差0）。这与T=1的代数退化一致，不是按任务名切回旧模型。",
        "",
        "## 1. 修改的是哪里",
        "",
        "上一版虽然在规划中展开未来，但用来评价经验时效的实际反馈仍只有一步：两步任务的第一步反馈恒为零，后来发生的成败没有直接用于评价该前缀的经验选择。",
        "",
        "本轮保留每一步动作结果出现前的事实预测m[t,k]，实际反馈到达后记e[t,k]=||m[t,k]-f[t]||²/F。回合真实结束后，按原gamma=.95形成前缀信用：",
        "",
        "    E[t,k] = sum_{h=t}^{T-1} gamma^(h-t) e[h,k] / sum_{h=t}^{T-1} gamma^(h-t)",
        "",
        "随后仍由当前条件检索这些实际验证过的信用，调整历史经验的时效分配。范围分配、候选经验分布、规划、探索、神经权重和各常数都未改变。每回合各前缀质量1/T，回合原始总质量为1；不是把同一后果当成T次独立实验。普通事实每个动作只写一次，未终止回合照常行动和记事实。",
        "",
        "这评价的是实际执行路径上的预测质量，不是因果责任百分比，也不代表每个经验候选都独立运行了自己的策略。后续预测使用后续时刻的记忆，不能冒充第一步前已经知道完整未来。因此没有用假设后续总选最优动作的max-Q直接评价实际含探索的轨迹。",
        "",
        link("完整数学推理", "MATH.md") + "；" + link("实际实现", "program.py") + "。",
        "",
        "## 2. 有限实验范围与成本",
        "",
        f"- 新种子：{contract['seeds']}。每个task/seed均运行五组，组内128回合。",
        f"- 4个原任务 × 8个种子 × 5组 = {result['runs']}个运行；实际{result['actual_episodes']}回合、{result['actual_actions']}动作。不是把这些相关回合当成20480个独立科学种子。",
        f"- 当前新网络{model['parameters']}个固定参数（{model['nonzero_parameters']}个非零），参数更新{model['parameter_updates']}；事实记忆、经验信用正常在线改变。旧强对照保留其原网络，不为了参数数量人为加大。",
        f"- 四个独立task/seed工作进程，单进程Torch 1线程；主实验外层实测{receipts['capture1']['wall_seconds']:.3f}秒，首次exit {receipts['capture1']['exit_code']}，未重跑。不是8小时/3小时训练。",
        "- 总计75条额外手工测试事件单列：首次六项测试61条、诊断7条、修正后的单项测试7条；不混入主环境回合。",
        "- 只重用原世界机制跑本次四任务新种子；没有重跑旧输出。其余六个旧任务未重测，不宣称全任务或真实追逐地图验证。没有恢复自动任务、启动参数训练或推送Git。",
        "",
        "## 3. 全部窗口结果",
        "",
        "以下均为实际任务成功率%，每格8个种子等权。窗口按1起始回合编号；反转任务在第65回合切换。",
        "",
    ]
    for task in contract["tasks"]:
        lines += [f"### {tasks[task]}", "", "| 方法 | 1–32 | 33–64 | 65–96 | 97–128 | 全部128 |", "|---|---:|---:|---:|---:|---:|"]
        for variant in contract["variants"]:
            s = result["summary"][task][variant]
            lines.append("| " + names[variant] + " | " + " | ".join(f"{100*s[w]:.2f}" for w in windows) + " |")
        lines.append("")
    lines += [
        "## 4. 两步任务的配对差异",
        "",
        "V244减去对应对照，单位百分点。种子是配对单位；以下是描述性结果，没有事后选阈值宣称正式总体显著。",
        "",
        "| 对照 | 窗口 | 平均差 | 提高 / 持平 / 降低 |",
        "|---|---|---:|---:|",
    ]
    comparisons = review["comparisons"]["delayed"]["episode_path"]
    for other in ["v243_mean", "episode_step", "v241_outcome", "v235_age"]:
        for window in windows:
            c = comparisons[other][window]
            lines.append(f"| {names[other]} | {window_names[window]} | {100*c['mean']:+.4f} | {c['positive']} / {c['zero']} / {c['negative']} |")
    lines += [
        "",
        "## 5. 仍然暴露的问题：冷启动的行动链",
        "",
        "事后只读重建真实两步行动。正确动作标签仅来自评估器，在诊断中使用，没有反馈给学习网络。不同策略会走出不同历史，这不是共同状态上的独立因果分解。",
        "",
        "| 方法 | 窗口 | 回合数 | 首步正确数 | 最终成功数 | 首步正确后第二步正确率 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for window in ["first32", "all"]:
        for variant in contract["variants"]:
            d = diagnostic["actual_delayed_chain"][variant][window]
            lines.append(f"| {names[variant]} | {window_names[window]} | {d['episodes']} | {d['first_correct']} | {d['success']} | {100*d['second_accuracy_given_first_correct']:.2f}% |")
    lines += [
        "",
        "全128回合V244相对V243，首步正确774→797、成功666→689；但前32回合最终成功仍115次，旧强对照是149次，初期首步与续步都有差距。末端反馈回传能改善一部分中后段经验评价，不能单靠它补出早期没有获得的好行动经历。",
        "",
        "**下一关键断点是“早期候选经验分布怎样转成行动价值”，不是继续盲调遗忘速度或延长训练。** 现有数据指出问题所在的阶段，但还不能唯一判定是条件共享、未知结果质量还是规划混合造成；需要保持同一实际历史做有针对性的价值/行动分解，而不能凭这张表宣布某个模块是唯一根因。本轮不再追加追正收益实验。",
        "",
        "## 6. 失败保留与核对范围",
        "",
        "首次六项单元测试为5通过、1失败，exit1原样保留。失败项误把“回合内各步误差完全相同”的用例当作两分支应有差异的用例；常数误差的归一化后缀平均必然仍是该常数。只新增非退化的两步定向用例，首次exit0；原失败测试和神经实现均未为此修改，其余五项没有重复执行。不是把首轮测试报为全通过。",
        "",
        link("测试错误及修正说明", "unit_correction.md") + "；" + link("首次失败记录", "unit1/exit.json") + "；" + link("单项定向验证", "unit2_directed/exit.json") + "。",
        "",
        f"存储复算首次exit {receipts['review1']['exit_code']}，读取全部{review['actual_records_read']}条实际记录，重建{review['actual_episodes_reconstructed']}回合，核对{review['completed_episode_credits_checked']}条完整回合信用以及候选分布、分配、原始误差、采样动作、结果、CRN、单步等价和参数散列；不调用环境或重新运行学习器。",
        "",
        "复算由另写的NumPy公式完成，但仍是本代理内部核对，不是独立科学复现。它没有逐轨迹独立重算全部后继Q；完整后继Q只做了定向公式核对。旧强对照的预测也没有在存储审查中重新推导，其实际动作/结果/计数/参数散列得到核对。",
        "",
        f"{len(inputs)}个声明输入在原运行前后不变；写报告时逐文件SHA再读一致：{sum(current_match.values())}/{len(inputs)}。这是声明输入范围，不是整个仓库审计。当前固定权重散列：`{model['weights_sha256']}`。",
        "",
        "## 原始入口",
        "",
        "- " + link("事前有限契约", "contract.json"),
        "- " + link("完整结果与每种子数值", "run1/result.json"),
        "- " + link("存储复算及全部配对差异", "run1/stored_review.json"),
        "- " + link("实际行动链诊断", "run1/diagnostic.json"),
        "- " + link("主实验首次退出记录", "capture1/exit.json"),
        "- " + link("存储复算首次退出记录", "review1/exit.json"),
        "",
    ]
    with (ROOT / "RESULTS.md").open("x", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines))
    report = {
        "version": "trajectory_credit_v244",
        "claim": "partial_delayed_credit_repair_not_overall_superiority",
        "summary": result["summary"],
        "delayed_paired_comparisons": comparisons,
        "single_step_equivalence": review["single_step_equivalence"],
        "actual_delayed_chain": diagnostic["actual_delayed_chain"],
        "actual_episodes": result["actual_episodes"],
        "actual_actions": result["actual_actions"],
        "manual_unit_events": {"first_suite": 61, "diagnostic": 7, "new_directed_test": 7},
        "parameter_updates": result["parameter_updates"],
        "model": model,
        "receipts": receipts,
        "report_time_declared_input_matches": current_match,
        "not_retested": "Six other original tasks, full family, and chase-map experiments.",
        "independent_scientific_replication": False,
    }
    with (ROOT / "report.json").open("x", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(json.dumps({"report": str(ROOT / "RESULTS.md"), "declared_inputs_match": all(current_match.values()), "declared_input_count": len(inputs), "new_environment_calls": 0}, ensure_ascii=False))


if __name__ == "__main__":
    main()
