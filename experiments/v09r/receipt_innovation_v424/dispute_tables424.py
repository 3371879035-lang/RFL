"""Read the observed second trials; no simulation or training."""
import gzip,json,hashlib
from pathlib import Path
here=Path(__file__).resolve().parent
def readj(p):return json.loads(p.read_text(encoding='utf-8'))
def main():
 o=here/'dispute1';a=readj(o/'result.json');f=readj(here/'dispute_fit'/'model.json');r=[]
 for w in a['workers']:
  p=o/f"{w['i']}.json.gz";assert hashlib.sha256(p.read_bytes()).hexdigest()==w['sha']
  with gzip.open(p,'rt',encoding='utf-8') as g:r+=json.load(g)
 n=len(r);co=a['counts'];st=a['policies'];assert n==co['resolutions'];tot=lambda row,k:(row['kept'][k]==row['q'])*sum(row['halves']);sd=lambda n:f'{n:+.6f}'
 for k,z in st.items():
  ns=[tot(x,'resolve')-tot(x,k) for x in r];assert abs(sum(ns)/(32*n)-z['resolved_minus_this'])<1e-12 and sum(v>0 for v in ns)==z['better'] and sum(v<0 for v in ns)==z['worse']
 names={'resolve':'按另一次实际检验修正','masked':'花同一张票但遮结果','eight':'第一次只用8类、不读历史条件','full':'第一次就相信历史条件读法','empirical':'本案所有实际练习的带符号均值','repeat_alone':'只依据最后一次复试的带符号差'}
 tx=['# 分歧后，另一场真正的实践能裁决吗？','',f"这是在V424主实验暴露问题后，锁定办法再换新扰动实际跑的检查，不把上下两批拼成一个大样本。练习样本中在342个锚点（185个不同数字根号）观察过此类争议，共1,234个带分歧的真实首读和6,170个不同复试的有序配对。权重不是人为规定的：在独立后续实践的平方损失下，只在这类二选一争议中，历史附加条件在两个读法之间的混合系数 λ={f['lambda_history']['value']:.4f}（不约束估值 {f['lambda_history']['unconstrained']:+.4f}），下一次实试对已有估计的修正系数 γ={f['gamma_actual']['value']:.4f}。λ=0只表示本次拟合不支持强行叠加这条条件；基础读法本身仍检索和学习历史。系数不是因果占比。",'',f"新扰动下总计 {co['ordinary']:,} 普通开局、{co['failed']:,} 失败。在 {co['first']:,} 原未决获票者上真正做了共同的第一次验证，耗 {a['all_screen_step5']:,} 步。两种读法有 {co['all_disputes']} 次行动分歧，其中 {n} 次是约定的“原行动 vs 刚实试的改法”（{a['unique_resolved_ids']} 个不同数字根号）。只给这 {n} 次再开一局；多出的实试耗 {a['step6_disputed']:,} 步。试前封存全部五种回执对应的决定，试后另32次配对未来验收。其余案例未追加该检验，不能推断其绝对改进或受损。调查和盲评整轮约 {readj(o/'exit.json')['wall']/60:.2f} 分钟，{a['physical']['episodes']:,} 次实际环境运行、{a['physical']['steps']:,} 步（含共同前段和配对测量，不是独立研究N）。",'',f"新增一次整套复试的效用差分布（差:次数）：{a['second_observation_histogram']}。",'','| 裁决读法 | 留改法数 | 相对未修改行动的效用/争议案 | 新裁决减此法 | 行动不同 | 更好/更差/相等 | 两半各16次 |','|---|---:|---:|---:|---:|---|---|']
 for k,name in names.items():
  z=st[k];tx.append(f"| {name} | {z['retained']} | {sd(z['mean_over_unchanged'])} | {sd(z['resolved_minus_this'])} | {z['changed']} | {z['better']}/{z['worse']}/{z['equal']} | {' / '.join(map(sd,z['halves']))} |")
 tx+=['','上表的均值只针对产生该种行动分歧的案例。遮住复试结果的组付同样的成本，检验读结果本身；如果不复试而直接停手，动作可相同但更省。普通补练也看到了完全相同的两次实际试验和此前本案经验，在争议的同一对行动间做决定。不把“比遮住证据强”写成“胜过普通补练”。']
 for sgn,name in ((1,'有益'),(-1,'有害')):
  z=[x for x in r if sgn*(tot(x,'resolve')-tot(x,'masked'))>0]
  if z:
   x=max(z,key=lambda x:sgn*(tot(x,'resolve')-tot(x,'masked')));tx+=['',f"{name}改判示例 {x['id']}：首试差 {x['first']:+d}，复试差 {x['repeat']:+d}；复试前估计 {x['evidence'][2]:+.4f}，复试后 {x['joined']:+.4f}。两半独立未来中，改法相对原行动各为 {x['halves'][0]/16:+.4f}、{x['halves'][1]/16:+.4f}。这是单例，不代表总体。"]
 tx+=['','[冻结的裁决办法](DISPUTE.md) · [两项学习系数](dispute_fit/model.json) · [完整实测数据](dispute1/result.json)。']
 (here/'DISPUTE_RESULTS.md').write_text('\n'.join(tx)+'\n',encoding='utf-8')
if __name__=='__main__':main()
