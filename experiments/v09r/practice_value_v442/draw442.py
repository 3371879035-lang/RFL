from engine442 import V,rd
from html import escape
def main():
 s=rd(V/'result.json');z=rd(V/'matching.json');p=s['primary'];ct=s['contrasts'];v=['<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="692" viewBox="0 0 1040 692"><rect width="1040" height="692" fill="#fbfaf6"/><style>text{font-family:Microsoft YaHei,Segoe UI,sans-serif;fill:#18363b}</style>']
 def txt(x,y,t,fs=15,w=400,anchor='start'):v.append(f'<text x="{x:.2f}" y="{y:.2f}" font-size="{fs}" font-weight="{w}" text-anchor="{anchor}">{escape(str(t))}</text>')
 def line(x,y,X,Y,c='#c8d2ce',t=1):v.append(f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{X:.2f}" y2="{Y:.2f}" stroke="{c}" stroke-width="{t}"/>')
 def dot(x,y,c,r=5):v.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{c}"/>')
 txt(32,46,'先多试一步，还是现在就验证？',29,650);txt(32,77,f'{s["roots"]:,} 个新起点；选择在结果之前签下，后续行动由真实整套验证决定。',15)
 txt(35,134,'在回访中多买一段短观察的比例',18,650);txt(547,134,'计入试错成本的未来净改善差 / 千次',18,650)
 for i,(k,name) in enumerate([('learned','完整配对练习'),('quarter','四分之一剂量'),('legacy','上轮自主试验'),('ordinary','普通补练')]):
  x=178;y=185+i*50;rate=p[k]['shorts']['balanced'];txt(36,y+4,name,15);line(x,y,x+222,y,'#e5e7dd',12);line(x,y,x+222*rate,y,'#248277',12);txt(x+230,y+5,f'{100*rate:.1f}%')
 rows=[('新 − 普通',ct['learned_minus_ordinary']['area']['balanced']),('新 − 上轮',ct['learned_minus_legacy']['area']['balanced']),('新 − 打乱反馈',ct['learned_minus_shuffle']['area']['balanced']),('新 − 等配额随机',z['matched']['area']['balanced'])]
 m=max(.02,max(abs(j)*1000 for _,a in rows for j in a)*1.1);xr=lambda a:803+166*a*1000/m;line(803,152,803,366,'#9aadaa',2)
 for i,(label,ci) in enumerate(rows):
  y=185+i*50;txt(543,y+5,label);line(xr(ci[1]),y,xr(ci[2]),y,'#a45833',3);dot(xr(ci[0]),y,'#a45833');txt(xr(ci[0]),y-10,f'{ci[0]*1000:+.2f}',12,400,'middle')
 txt(803,385,'0',12,400,'middle');txt(32,427,'预报更值得问的问题，实际也更值得问吗？',18,650)
 bs=[b for b in z['forecast_bins'] if b['actual'] is not None];M=max(.05,max(abs(vv)*1000 for b in bs for n in ('pred','actual') for vv in b[n])*1.13);yc=lambda a:543-77*a*1000/M;line(110,543,957,543,'#9aadaa');cols=['#287a74','#ad6038'];txt(708,431,'绿：试前预测   棕：问后的实际结果',13)
 for j,b in enumerate(z['forecast_bins']):
  x=160+j*176;txt(x,645,'预报从低到高 '+str(j+1),13,400,'middle')
  for i,n in enumerate(('pred','actual')):
   if b[n] is not None:
    mu,lo,hi=b[n];xx=x-13+i*26;line(xx,yc(lo),xx,yc(hi),cols[i],2.5);dot(xx,yc(mu),cols[i],5)
 txt(32,675,'右上正值才是新方法更好；下图比较四个真实付费短试题相对普通路线的价值，按事前预报分组。',13)
 with (V/'choice.svg').open('x',encoding='utf8') as fp:fp.write(''.join(v)+'</svg>')
if __name__=='__main__':main()

