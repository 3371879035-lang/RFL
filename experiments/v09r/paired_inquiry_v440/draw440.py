from common440 import *
from html import escape
def main():
 r=rd(W/'result.json');ns=[('paired','原定配对选题'),('v439','上一轮自主选题'),('trained','确实训练过的选题器'),('calibrated','训练后校准估值'),('whole_again','固定多练一次整套')]
 colors=['#187171','#566878','#a45222','#624a9c','#2f69a1'];co=r['comparisons']
 svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1090" height="440" viewBox="0 0 1090 440"><rect width="1090" height="440" fill="#fcfaf7"/><style>text{font-family:Microsoft YaHei,system-ui,sans-serif;fill:#122a34}</style>']
 def txt(x,y,s,sz=14,anc='start',weight=400):svg.append(f'<text x="{x}" y="{y}" text-anchor="{anc}" font-size="{sz}" font-weight="{weight}">{escape(str(s))}</text>')
 txt(27,42,'追加调查或补练，比直接整套验证好多少？',26,weight=700);txt(27,71,f'{r["roots"]:,} 个新任务起点；点为成对均值，线为按起点重采样的描述性 95% 区间。数值单位均为原净收益 ×1,000。',14)
 for (label,key,x1,x2) in [('独立新局净收益差','net',265,596),('计入试错时间的平均收益差','area',713,1044)]:
  vals=np.array([co[n+'__direct'][key] for n,s in ns])*1000;lo=min(0,vals[:,1].min());hi=max(0,vals[:,2].max());step=max(.1,round((hi-lo)/4,1));mn=np.floor(lo/step)*step;mx=np.ceil(hi/step)*step
  def xx(x):return x1+(x-mn)/(mx-mn)*(x2-x1)
  txt((x1+x2)/2,112,label,17,'middle',600)
  for v in np.arange(mn+.0,mx+step*.01,step):
   xp=xx(v);svg.append(f'<line x1="{xp:.1f}" y1="135" x2="{xp:.1f}" y2="346" stroke="'+('#40484c' if abs(v)<1e-7 else '#deddd8')+'" stroke-width="'+('1.7' if abs(v)<1e-7 else '1')+'"/>');txt(xp,370,f'{v:.1f}',12,'middle')
  for i,(point,l,h) in enumerate(vals):
   yy=157+42*i;c=colors[i];svg.append(f'<line x1="{xx(l):.2f}" y1="{yy}" x2="{xx(h):.2f}" y2="{yy}" stroke="{c}" stroke-width="3.5"/><circle cx="{xx(point):.2f}" cy="{yy}" r="5" fill="{c}"/>')
 for i,(n,s) in enumerate(ns):txt(30,162+i*42,s);txt(27,414,'正值在零线右边。这里只比较固定候选与局部模拟任务，不是整图胜率。',13) if i==0 else None
 svg.append('</svg>')
 with (W/'comparisons.svg').open('x',encoding='utf8') as f:f.write(''.join(svg))
if __name__=='__main__':main()

