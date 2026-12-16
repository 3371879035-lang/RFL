"""Post-run decomposition using the saved case ledger. Does not choose a new threshold, refit, or rerun a task."""
from pathlib import Path
import csv,json
from collections import Counter
import numpy as np
P=Path(__file__).resolve().parent
def main():
 with (P/'primary_cases.tsv').open(encoding='utf8') as fi:rows=list(csv.DictReader(fi,delimiter='\t'))
 H=np.array([[int(r[k]) for k in ('held_sum_16a','held_sum_16b')] for r in rows]);a=np.array([int(r['keep_read']) for r in rows]);b=np.array([int(r['keep_mask']) for r in rows]);d=a-b;y=H.sum(1);base=np.array([float(r['value_mask']) for r in rows]);shift=np.array([float(r['value_read']) for r in rows])-base;tie=np.array([all(int(r[k])//16==2 for k in ('terminal8','terminal9')) for r in rows]);changed=d!=0;res={}
 for key,ok in [('所有翻转',changed),('原不留、现在留',d==1),('原留、现在不留',d==-1),('两次现场净分均零且翻转',changed&tie)]:
  n=int(ok.sum());v=(d*y)[ok];res[key]=dict(n=n,better=int((v>0).sum()),worse=int((v<0).sum()),same_measured=int((v==0).sum()),later_advantage_sum=int(v.sum()),both_16_support=int(np.all(d[ok,None]*H[ok]>0,axis=1).sum()),both_16_oppose=int(np.all(d[ok,None]*H[ok]<0,axis=1).sum()),old_abs_value_min_med_max=np.quantile(abs(base[ok]),[0,.5,1]).tolist() if n else [],abs_change_min_med_max=np.quantile(abs(shift[ok]),[0,.5,1]).tolist() if n else [],zero8and9=int((tie&ok).sum()))
 zs=res['所有翻转'];v=json.loads((P/'result.json').read_bytes());dec=v['primary']['algorithms']['masked'];assert len(rows)==v['primary']['n'] and zs['n']==dec['different'] and np.isclose(zs['later_advantage_sum']/(32*len(rows)),dec['selected_minus'])
 p=v['audit']['workers'];precision=dict(reads=sum(r['precision']['reads'] for r in p),single_precision_decisions_changed=sum(r['precision']['single_flips'] for r in p),max_single_post_delta=max(r['precision']['max_single_post'] for r in p),max_algebraic_batch_post_delta=max(r['precision']['max_native_post'] for r in p))
 with (P/'decision_gap.json').open('x',encoding='utf8') as f:json.dump(dict(posthoc=True,groups=res,precision=precision),f,indent=2,ensure_ascii=False)
 t=['# V430｜过程预测小幅变准，为什么实际选择反而变差？','', '这是锁后定位，未重设门槛或选择超参数。固定原来的实践和可见终态，仅比较加入中途读数前后的最终留用决定。','', '|翻转类型|案例|改好/改坏/本次未分|后续32次的累计净差|两批都支持/都反对|原判断值距零的中位数|','|---|---:|---:|---:|---:|---:|']
 for k,o in res.items():
  t.append(f"|{k}|{o['n']}|{o['better']}/{o['worse']}/{o['same_measured']}|{o['later_advantage_sum']:+d}|{o['both_16_support']}/{o['both_16_oppose']}|{o['old_abs_value_min_med_max'][1]:.6f}|")
 t+=['',f"模型后果概率的最高类别只改变了 {v['primary']['evidence']['choice']['stage']['t9']['posterior_argmax_changed']} 次，真实留用决定却改变 {zs['n']} 次。两者本来就是不同问题：当前读法把概率增量按历史类别平均后果换成一个数，加在旧的留用判断值上，再按正负作决定。全部翻转中，原值距零的范围 {zs['old_abs_value_min_med_max'][0]:.8f} 到 {zs['old_abs_value_min_med_max'][2]:.6f}。这解释了小的数值修正为什么足以翻转动作，但不证明应加一条人为死区。应检验改变决定的收益/损失本身，不能用一般性的预测校准代替。",'','## 首次只读复核的误差','',f"首个复核器把封存时批量预测多个可能终态改成逐个调用，仍要求1e-11级的数值一致，因float32矩阵乘法批次形状不同而在断言处退出。第一处：同一模型的单行/原批量后验差 {json.loads((P/'first_reader_mismatch.json').read_bytes())['single_vs_recorded_p_max']:.3g}。保留首个读器和日志；用原先封存的可行终态全集重建，原始条件对数似然精确相同，再用独立公式复算后验。全 {precision['reads']} 个分支读数对照中，单行版本造成的留用决策差 {precision['single_precision_decisions_changed']} 个，最大后验差 {precision['max_single_post_delta']:.3g}；按真实封存形状的代数重建残差最多 {precision['max_algebraic_batch_post_delta']:.3g}。没有重训、重跑现场或改变被测模型。",'','[首次日志](audit.log) · [首次误差实测](first_reader_mismatch.json) · [最终复核](blind1/audit.json)']
 pos=t.index('## 首次只读复核的误差');t[pos:pos]=['翻转发生在哪些案例？主组 255 案中有 238 案最后两次现场净分都是零，34 次翻转都出现在这里。以来源3、窗口26、轨道U、案53:22为例，模型先规定看动作改变后第3步的通道8：若目标有益，该值高于原法的概率为29.1%；若有害，为18.3%。实测确实更高，但两次整套练习的净分都为零。这条读数使有益概率从6.17%升到6.69%，留用值从−0.00218变成+0.00238，模型于是留用；锁定后两批各16次却分别净损1和1。这是符合“两批都反对增留”的第一例，并非说这个通道总是误导。','']
 with (P/'DECISION.md').open('x',encoding='utf8') as f:f.write('\n'.join(t)+'\n')
 print(res,precision)
if __name__=='__main__':main()
