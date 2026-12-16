"""Comparison graphic from saved root paired contrasts."""
import json,html
from pathlib import Path
H=Path(__file__).parent;rd=lambda p:json.loads((H/p).read_bytes());r=rd('reader_shadow.json')['contrasts'];q=rd('ordinary_readout.json')['vs_ordinary']
S=['<svg xmlns="http://www.w3.org/2000/svg" width="940" height="405" viewBox="0 0 940 405" role="img" aria-label="区分读数价值与整次提问价值"><title>区分读数价值与整次提问价值</title><rect width="940" height="405" fill="#fafbf9"/>']
def txt(x,y,s,sz=16,col='#17322d',bold=False):S.append(f'<text x="{x}" y="{y}" font-size="{sz}" fill="{col}" font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif" font-weight="{700 if bold else 400}">{html.escape(s)}</text>')
txt(23,34,'同样一条反馈：读它值多少？为它多练一次又值多少？',23,bold=True)
txt(23,61,'V443 · 全部盲测起点配对 · 均值及点态 95% 区间 · 正数偏向新读法',14,'#405651')
for i,(title,unit,lo,hi,series) in enumerate([
 ('同一试验已付费：读 vs 不读','独立未来净值差 ×1,000',-.4,1.75,[(r['margin_global__mask']['future'],'全局减弱'),(r['margin_context__mask']['future'],'按情形读')]),
 ('从头选择：买题并读 vs 普通补练','折算实试用时的净值差 ×1,000',-.52,.52,[(q['margin_global']['area'],'全局减弱'),(q['margin_context']['area'],'按情形读')])]):
  yy=96+i*141;X=lambda v:320+460*(v-lo)/(hi-lo);zero=X(0)
  txt(23,yy,title,18,bold=True);txt(523,yy,unit,14,'#405651')
  S.append(f'<line x1="{zero:.2f}" x2="{zero:.2f}" y1="{yy+9}" y2="{yy+93}" stroke="#84948b" stroke-dasharray="4 4"/>')
  for j,(v,nm) in enumerate(series):
   a,l,h=[1000*g for g in v];y=yy+36*j+36;c=['#12765e','#3159a5'][j]
   txt(67,y+5,nm,15);S.append(f'<path d="M{X(l):.2f} {y} H{X(h):.2f} M{X(l):.2f} {y-5}v10 M{X(h):.2f} {y-5}v10" stroke="{c}" stroke-width="2.3" fill="none"/><circle cx="{X(a):.2f}" cy="{y}" r="5" fill="{c}"/>');txt(805,y+5,f'{a:+.3f}',16,c,True)
  txt(zero-4,yy+108,'0',12)
txt(23,381,'两图横轴不同。下图额外花费平均约 10.31 步；这不是成功率，也不是通用能力分。',14,'#405651')
S.append('</svg>');(H/'reading_value.svg').open('x',encoding='utf8').write(''.join(S))
