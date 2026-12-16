"""Independently read the human-facing row table. No rollout, refitting or threshold search."""
from pathlib import Path
import csv,json,hashlib
import numpy as np
P=Path(__file__).resolve().parent
def main():
 with (P/'primary_cases.tsv').open(encoding='utf8') as f:r=list(csv.DictReader(f,delimiter='\t'))
 x=json.loads((P/'result.json').read_bytes());u=x['groups']['main'];H=np.array([[int(v[k]) for k in ('future_A_sum16','future_B_sum16')] for v in r]);total=H.sum(1);a=np.array([int(v['choice']) for v in r]);b=np.array([int(v['ordinary3']) for v in r]);m=np.array([int(v['masked']) for v in r]);out={}
 for k,aa in [('new_only',(a==1)&(b==0)),('ordinary_only',(a==0)&(b==1)),('both_keep',(a==1)&(b==1)),('both_decline',(a==0)&(b==0))]:
  z=total[aa];out[k]=dict(n=int(sum(aa)),target_helped=int(sum(z>0)),target_hurt=int(sum(z<0)),measured_tie=int(sum(z==0)),sum_both=H[aa].sum(0).tolist(),net=int(z.sum()))
 assert len(r)==u['n'];assert int(((a-b)*total).sum())==u['choice_minus']['ordinary3']['net_units_across_32']==out['new_only']['net']-out['ordinary_only']['net']
 assert int(((a-m)*total).sum())==0 and np.array_equal(H[a!=m],np.zeros_like(H[a!=m]))
 for nm,z in u['arms'].items():
  ax=np.array([int(v[nm]) for v in r]);assert int(ax.sum())==z['kept'] and np.allclose((ax[:,None]*H).mean(0)/16,z['utility_halves'])
 delta=int(((a-b)*total).sum());v={'complete':True,'groups':out,'primary_n':len(r),'vs_ordinary_units':delta,'source':hashlib.sha256((P/'primary_cases.tsv').read_bytes()).hexdigest()};json.dump(v,(P/'decision_accounting.json').open('x',encoding='utf8'),indent=2)
 q=out['new_only'];j=out['ordinary_only'];k=out['both_keep']
 t=['# 为什么整套方法比普通补练低：配对账目','这些都是行动已锁定后的解释，不用于再选阈值。此处“有益、有害、持平”指随后两批合计32次的有限观测。','',
 f"只有过程法留用的 {q['n']} 个改法，实测有益{q['target_helped']}、有害{q['target_hurt']}、持平{q['measured_tie']}，加总 {q['net']:+d} 个后果单位。只有普通补练留用的 {j['n']} 个改法，两半合计 {j['net']:+d} 个单位。两者相减 = {delta:+d}；除以 {len(r)}案 × 32次 = {delta/(32*len(r)):+.6f}，与报告的配对均差一致。双方都留用的 {k['n']} 案不贡献两法差距。",
 '同一路线、同成本但遮住过程的模型，与读过程的模型只差3个行动；3案两批净值各自都为零。故相对普通补练的总体差距，不能归到本轮新增的一条读数；共用的行动估计/原有路径在没有这条读数时已经落后。三次判平也不是证明这类行动一般等效。','',
 '下一步应保留这项过程预测作诊断能力，但让工作假设指向可改变后果的对照：同类条件下两种合理整套做法若对应不同症结，各自预期看到什么不同的过程、能否使以后的失败减少？先封存预测，再亲自试法，最后以另外的扰动检验。不是见到某个通道就奖惩，也不是提高或降低一条留用阈值。','',
 '[完整结果](RESULT.md) · [对应逐案表](primary_cases.tsv) · [账目数值](decision_accounting.json) · [报告生成校对](publication_check/verified.json)']
 (P/'DECISION.md').open('x',encoding='utf8').write('\n'.join(t)+'\n');print(delta,q,j)
if __name__=='__main__':main()
