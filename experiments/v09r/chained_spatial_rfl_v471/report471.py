"""Create the human report from independently audited machine results."""
import json
from pathlib import Path
D=Path(__file__).resolve().parent
def report(r):
 s=r['discovery'];out=['# v471｜空间回执、区域改法与真实成本门控','',f"审计状态：**{r['status']}**。",'','## 先拆分旧开发证据',f"v470 第二开发面板 64 份真实修复回执，256 张新带，原案/第一改配对复现 {s['repro']} 张。原语事后逐带最优 {s['any']}/{s['repro']}，同一回执固定一个程序 {s['fixed']}/256；已选地址换出口最多 {s['same']} 张；原提案实际 {s['picked']}/256。历史 v469 开发面板为 45×4，复现 140，逐带最优 33、固定程序 29，和其正式命中 15/488 不是同一比率。",'','## v471 独立开发门','|版本|修复回执 / 带 / 复现|固定上限|真 / 摘 / 乱 / 封|校准 Brier（频率对照）|VOI 失败：门 / 停 / 全买（相对停的单侧95%下界）|','|---|---|---|---|---|---|']
 for tag,z in r['development'].items():
  a=z['panel'];c=a['counts'];g=z.get('voi');v='未运行'
  if g:
   d=g['arms'][0];v=f"{d['gated_fail']} / {d['stop_fail']} / {d['always_fail']} ({g['stop_lower95']:.4f})"
  l=lambda a:'/'.join(f'{x:.4f}' for x in a)
  out.append(f"|{tag}|{c['receipts']} / {c['den']} / {c['repro']}|{c['fixed']}|"+' / '.join(str(c.get(k,0)) for k in ('full','summary','shuffle','sealed'))+f"|{l(a['brier'])} ({l(a['freq_brier'])})|{v}|")
 if r['status']=='FORMAL_COMPLETE':
  out+=['','## 一次性正式开盲','机制与自然流分别裁决；正号统一表示有利。每行给配对差、家族同时 95% 双侧区间；无支撑为不可估。','|族 / 指标|配对差|同时区间|通过|','|---|---:|---|---|']
  for fam in ('mechanism','learning'):
   for k,d in r[fam]['metrics'].items():
    vals=['不可估' if d[h] is None else f"{d[h]:.5f}" for h in ('point','low','high')];out.append(f"|{fam} / {k}|{vals[0]}|[{vals[1]}, {vals[2]}]|{d['passed']}|")
  out+=['',f"严格链计数：{r['mechanism']['counts']}。",f"学习臂物理账本（依次 RFL/普通）：{r['learning']['arms']}。"]
 else:out+=['','**未开盲**：开发门为交集，不以某个局部正数代替整体验收。无正式训练或正式机制/学习成绩可报告。']
 out+=['','## 复核','指定 Python 在本目录执行 `-B audit471.py`。原始试探与分母、配对记录、锁及指纹见本目录机器文件；开发结果不是正式证据。']
 (D/'README.md').write_text('\n'.join(out)+'\n',encoding='utf-8')
if __name__=='__main__':report(json.loads((D/'RESULTS.json').read_bytes()))

