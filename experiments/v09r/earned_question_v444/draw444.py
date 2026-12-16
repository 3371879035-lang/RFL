"""Visualize the actual decisions and opportunity costs, not a synthetic learning curve."""
from pathlib import Path
import json,html
N=Path(__file__).resolve().parent;rd=lambda s:json.loads((N/s).read_bytes())
def main():
 r=rd('result.json');f=rd('factual/result.json');root=r['roots'];v=r['visits'];arm=r['arms']['joined'];s=['<svg xmlns="http://www.w3.org/2000/svg" width="980" height="525" viewBox="0 0 980 525" role="img" aria-label="从反馈决定是否继续试验"><title>从反馈决定是否继续试验</title><rect width="980" height="525" fill="#fafbf8"/>']
 def txt(x,y,z,sz=16,col='#203d39',bold=False):s.append(f'<text x="{x}" y="{y}" fill="{col}" font-size="{sz}" font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif" font-weight="{700 if bold else 400}">{html.escape(str(z))}</text>')
 txt(26,38,'模型把试验时间花在了哪里？',25,bold=True);txt(26,66,f'V444 · {root:,} 个未见起点 · {v:,} 次回访 · 同一归因、实试、整套验证权限',14,'#47625b')
 for j,(lab,count) in enumerate(zip(['直接普通补练','查一侧就停','查完两侧'],arm['counts'])):
  y=100+32*j;txt(30,y,lab,15);s.append(f'<rect x="183" y="{y-11}" height="10" width="{460*count/v:.2f}" fill="{["#78988a","#c38848","#1a7465"][j]}"/>');txt(675,y,f'{count:,} 次（{count/v:.1%}）',15)
 txt(26,219,'与普通补练相比，算进试错时间后，是否更早得到好的行动？',20,bold=True);txt(26,247,'净效果差 ×1,000；非胜率。点为均值，线为按起点配对的95%点态区间。',14,'#47625b')
 rows=[('两步联动，主读者',r['comparisons']['joined__ordinary']['area']),('不分两步，一次买完',r['comparisons']['one_stage__ordinary']['area']),('少量练习，同一读者',r['comparisons']['quarter__ordinary']['area']),('只看自己选的经历（回放）',f['contrasts']['factual8__ordinary']['area'])]
 lo=min([0.]+[1000*x[1] for _,x in rows]);hi=max([0.]+[1000*x[2] for _,x in rows]);dx=max(.001,hi-lo);lo-=.10*dx;hi+=.10*dx;X=lambda v:300+465*(v-lo)/(hi-lo)
 s.append(f'<line x1="{X(0):.2f}" x2="{X(0):.2f}" y1="263" y2="419" stroke="#8d9d97" stroke-dasharray="3 4"/>')
 for j,(name,arr) in enumerate(rows):
  y=284+40*j;txt(30,y+5,name,15);a,l,h=[1000*g for g in arr];col='#146a58' if j==0 else '#476a83';s.append(f'<path d="M{X(l):.2f} {y} H{X(h):.2f} M{X(l):.2f} {y-5}v10 M{X(h):.2f} {y-5}v10" fill="none" stroke="{col}" stroke-width="2"/><circle cx="{X(a):.2f}" cy="{y}" r="5" fill="{col}"/>');txt(780,y+5,f'{a:+.3f} [{l:+.3f}, {h:+.3f}]',13,col)
 txt(X(0)-4,443,'0',12);txt(26,491,'主结果来自原生现场；“只看自己选的经历”重放同一批已付费路线，不是独立增加的实验组。',14,'#47625b');s.append('</svg>');(N/'decisions.svg').open('x',encoding='utf8').write(''.join(s))
if __name__=='__main__':main()
