from world441 import *
from html import escape
def main():
 d=rd(W/'result.json');pan=[('same','规律未变'),('changed','规律改变')];r=d['trust_prior'];sv=['<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="492" viewBox="0 0 1080 492"><rect width="1080" height="492" fill="#fbfaf7"/><style>text{font-family:Microsoft YaHei,system-ui,sans-serif;fill:#183338}</style>']
 def txt(x,y,s,sz=15,anc='start',w=400):sv.append(f'<text x="{x}" y="{y}" text-anchor="{anc}" font-size="{sz}" font-weight="{w}">{escape(str(s))}</text>')
 def line(x1,y1,x2,y2,c,w=1):sv.append(f'<line x1="{x1:.2f}" y1="{y1}" x2="{x2:.2f}" y2="{y2}" stroke="{c}" stroke-width="{w}"/>')
 def mark(z,y,mp,c):
  v,lo,hi=z;line(mp(lo),y,mp(hi),y,c,4);sv.append(f'<circle cx="{mp(v):.2f}" cy="{y}" r="6" fill="{c}"/>')
 txt(30,42,'同一份历史，两种回访：判断变了吗？行动变好了吗？',28,w=650)
 txt(30,73,f'{d["roots"]:,} 个新起点。点为按起点等权的均值，线为成对重采样的描述性 95% 区间。',14)
 txt(255,125,'第一次亲试后的旧经验权重',19,'middle',600);txt(778,125,'自主选题相对普通补练的收益差 ×1,000',18,'middle',600)
 trust=[d['previous_evidence'][b]['rho_after_identical_first_test'] for b,_ in pan];low=max(0,min(r-.035,min(v[1] for v in trust)-.025));high=min(1,max(r+.035,max(v[2] for v in trust)+.025));xl=lambda v:127+(v-low)/(high-low)*322
 line(xl(r),150,xl(r),337,'#7e8990',2);txt(xl(r),361,'试前 %.3f'%r,13,'middle');colors=['#116d68','#b66128']
 for k,((b,s),v) in enumerate(zip(pan,trust)):
  y=210+83*k;txt(38,y+5,s);mark(v,y,xl,colors[k]);txt(xl(v[0]),y-14,'%.3f'%v[0],13,'middle')
 vec=[]
 for b,_ in pan:
  m=d['comparisons'][b]['active__ordinary'];vec.extend([np.array(m['future'])*1000,np.array(m['area'])*1000])
 M=max(.05,max(float(np.max(abs(v))) for v in vec)*1.07);xr=lambda x:810+x/M*202;line(xr(0),152,xr(0),353,'#6e7e84',1.7);txt(xr(0),378,'0',13,'middle')
 for i,(name,v) in enumerate(zip(['未变 · 未来','未变 · 限时','改变 · 未来','改变 · 限时'],vec)):
  y=178+i*54;txt(515,y+5,name,14);mark(v,y,xr,colors[i//2]);txt(xr(v[0]),y-11,f'{v[0]:+.2f}',12,'middle')
 txt(32,422,'左：可信的是“使用历史的预测器”，不是模型知道了隐藏规律。',15)
 txt(32,451,'右：未来指独立新扰动；限时同时计入观察、练习与整套确认的花费。偏右才是自主选题占优。',15)
 sv.append('</svg>')
 with (W/'revisit.svg').open('x',encoding='utf8') as f:f.write(''.join(sv))
if __name__=='__main__':main()

