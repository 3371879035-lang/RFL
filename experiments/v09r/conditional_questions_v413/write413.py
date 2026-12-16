from common413 import *
from actor413 import ARMS
def make():
 out=P/'blind1';stable=read(out/'stable_information.json')['counts'];m=read(out/'metrics.json');d=read(out/'distance.json');t=read(P/'fit1'/'exit.json');a=m['mechanism'];g=m['groups'];q=m['counts'];f=m['flow'];z=m['forecasts'];v=a['groups'];N=q['eligible']
 names=dict(active='按终局信息选局、读实试',no_read='同局同票，但不读实试',uniform='同候选中随机选局、读实试',local_only='优先挑最可能只改局部的局、读实试',context_only='选同一局，但始终只信条件模型',v411='原 V411 边做边学')
 L=['# V413｜同一条经验，换哪个局面亲试？', '',
 '这个实验只检验一件事：遇到一条尚未证实的旧改法，模型能不能挑一个有辨别力的新局面去亲试，用所得反馈改善另一局的判断和操作。终局得分是检验，不是给模型额外的目标。','',
 f"复用了 {t['program_examples']//6:,} 个过去实际发生的练习失败；每个失败有六条候选。用 {sum(t['six_class_observations']):,} 条已执行的配对后果训练一个 {t['parameters']:,} 参数的条件网络和同数据的情境无关统计表。没有使用 V411/V412 盲考；18 个固定轮次。练习读取和拟合共 {t['wall']:.1f} 秒，不含当初采集旧练习的成本；没有重训底层控制器。", '',
 f"新盲考八个来源、两条任务线，共 {q['ordinary']:,} 个普通首局，{q['failed']:,} 个失败，{N:,} 个能调查。每组实际支付 {f['active']['tickets']:,} 张配对实试票，失败各三张、成功不触发。每张包括原操作、参照和被试改法三次模拟。盲考耗时 {m['exam_seconds']/60:.2f} 分钟。锁定后在八个新扰动复核；已知大家保留同一原方案且没有注册预测的案例不浪费评估回合。", '',
 '|执行策略|每个可调查失败的平均净效用|相对 V411|终局目标变化/失败|留用：有益/有害|普通+诊断步/失败（不含裁判）|','|---|---:|---:|---:|---:|---:|']
 for n in ARMS:
  r=f[n];L.append(f"|{names[n]}|{r['delta']/N:+.6f}|{(r['delta']-f['v411']['delta'])/N:+.6f}|{r['delta_goal']/N:+.6f}|{r['good']} / {r['bad']}|{(r['ordinary_steps']+r['paid_steps'])/N:.2f}|")
 L+=['','## 实际发生的反馈链','',f"在 {a['eligible_anchor']:,} 个可调查的早期案例中，{a['anchor_with_pending']:,} 个提名了仍未证实的改法。共有 {v:,} 个不重叠的完整比较，每个都有同一公开目标、同一时刻、同一原请求和替代请求的 2–3 个可试情境，以及另一局有可竞争的原 V411 选择。共 {q['offers']:,} 个可选情境。不是把“差不多相似”称作同一程序，也不意味着整局相同。没有匹配到的案例仍计入全流和成本。", '',
  f"两个预测器对后来该买哪张票持相反意见的比较有 {a['disagree']}/{v} 个；实际有正的预期决策信息价值（>1e−12）的 {stable['positive']} 个（初报 218，有 119 个是概率舍入的假阳性；修正未改变任何实际派票，详见 NUMERICS.md）。购票时与随机选择不同 {a['active_diff_random']} 个。一次实试使条件预测器的可信度相对初始 0.5 平均移动 {a['active_abs_cred_shift']/v:.4f}，其中 {a['cred_shift_gt_01']} 次超过 0.1。它是工作权重，不是原因概率。", '',
  f"与同一局同一张票、只是不读结果的对照相比，{a['active_target_change']} 次改变后来局面的提问／实试，{a['active_whole_change']} 次真正改变最后保留的整条操作。在八次复核的目标局面，{a['target_better']} 好、{a['target_worse']} 差、{a['target_tie']} 同，净效用和差 {a['target_gain']:+.3f}。后者除以组数 {v} 是比较内的平均，除以全部 {N} 个可调查失败才是全任务流效果。", '',
  '|选局方式|亲试仅改变局部|亲试翻转目标（正/负）|后来付费试旧改法|后来最终保留旧改法|', '|---|---:|---:|---:|---:|']
 for n in ('active','no_read','uniform','local_only','context_only'):
  r=g[n];L.append(f"|{names[n]}|{r.get('receipt_1',0)}|{r.get('receipt_4',0)} / {r.get('receipt_5',0)}|{r['target_try']}|{r['target_keep_j']}|")
 L+=['','## 终局预测，和行动分开看','', '目标是「这条确切改法相对于原程序会不会翻转任务目标」，不是整个任务本身成败。所有行预测同一批目标，评价时一视同仁实际试过那条改法。两列误差都是越低越好。五类终局另区分不翻转目标但改变效用，以及符号。','',
 '|信息来源|目标翻转 Brier|五类终局对数损失|预报翻转率|实测翻转率|','|---|---:|---:|---:|---:|']
 for n,nm in [('generic','只按目标和程序查历史'),('conditional','只读本局上下文和头两次实试'),('equal','两者各一半，不读另外一局实试'),('active','读模型所选的另外一局实试'),('uniform','读随机所选的另外一局实试'),('local_only','读最可能只改局部的另局实试'),('rotated','借用同来源/任务线/目标的下一条可信度（离线）')]:
  x=z[n];L.append(f"|{nm}|{x['goal_brier']:.6f}|{x['logloss']:.6f}|{x['predict_goal_flip']:.3%}|{x['goal_flip_rate']:.3%}|")
 L+=['','**证据距离：亲试别的局，还是当前这局？** 另做只读诊断，轮流取目标的八个真实扰动之一作为本局的实试，只在另七个上计分。它不是免成本的线上组，也没有改动任何留用决定。同一场景的八次轮换不当作八个独立样本。','',
 '|实试来源及其可用信息|目标翻转 Brier|五类终局对数损失|','|---|---:|---:|']
 for n,nm in [('equal','固定各半'),('external_terminal','另局，只读终局'),('external_process_also','另局，让局部变化也作为证据'),('own_terminal','本局，只读终局'),('own_process_also','本局，让局部变化也作为证据'),('conditional','只用原条件模型')]:
  x=d['scores'][n];L.append(f"|{nm}|{x[0]:.6f}|{x[1]:.6f}|")
 L+=['','## 来源差异和成本','', '|相对哪种对照|全流平均差（主动组减对照）|八来源：正/负/同|','|---|---:|---:|']
 for n,x in m['comparison'].items():
  L.append(f"|{names[n]}|{x['pooled_per_fail']:+.6f}|{x['sources_higher']} / {x['sources_lower']} / {x['sources_equal']}|")
 p=m['physical'];L+=['',f"逐条从原生轨迹重建：共 {p['episodes']:,} 次物理回合、{p['steps']:,} 个环境步（包括共用和评分运行）；表中的实际组别成本另算。相同的(任务、扰动、程序)只物理执行一次，不能把六组成本相加说成有六倍独立样本。公开任务池筛选另记在 metrics.json 的 common_setup。", '',
 '局限：比较的是小型模拟任务；同来源新任务，不是陌生任务族或追逐地图迁移。任务候选和改法仍有限；在一批已经看得到的任务中挑试，不等于预测未来会出现哪些任务。两种预测器的初始各半、跨局共用可信度都是需要接受检验的建模假设。它们不是发现了真正的因果解释。这不是 V412 与 V413 的同场排名；原 V411 已同场运行。','',
 '入口：MODEL.md / PROTOCOL.md / blind1/metrics.json / blind1/distance.json / blind1/audit.json；条件预测器及表在 fit1/actor.npz。保留零效应、不利结果和所有成功首局。']
 (P/'RESULTS.md').write_text('\n'.join(L)+'\n',encoding='utf8')
if __name__=='__main__':make()

