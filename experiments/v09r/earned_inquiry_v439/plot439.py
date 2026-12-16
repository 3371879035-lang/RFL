from pathlib import Path
import csv,math,html
H=Path(__file__).resolve().parent
def main():
 with (H/'budget_curve.csv').open(encoding='utf8') as f:rs=list(csv.DictReader(f))
 names={'adaptive':('反馈后自主选择','#18614f'),'direct':('同模型直接验证','#d67528'),'only_ordinary':('同模型只许直接／普通补练','#53739f'),'old_ordinary':('原强普通补练','#692b76')}
 vals={k:[(int(z['available_environment_steps']),float(z['available_net_gain'])) for z in rs if z['policy']==k] for k in names}
 hi=max(y for v in vals.values() for _,y in v);lo=min(0,min(y for v in vals.values() for _,y in v));pad=max((hi-lo)*.09,1e-5);hi+=pad;lo-=pad
 left,right,top,bottom=85,834,80,349;X=lambda x:left+(right-left)*x/128;Y=lambda y:bottom-(bottom-top)*(y-lo)/(hi-lo)
 parts=['<svg xmlns="http://www.w3.org/2000/svg" width="900" height="440" viewBox="0 0 900 440"><rect width="900" height="440" fill="white"/><g font-family="Microsoft YaHei, sans-serif" fill="#25303b"><text x="44" y="35" font-size="21" font-weight="bold">同样的环境步数，已经能用上怎样的改法？</text><text x="45" y="61" font-size="13">新扰动净改善（相对原法）；未完成独立验证时仍按原法执行。每个不同任务起点等权。</text>']
 for k in range(6):
  y=lo+(hi-lo)*k/5;parts.append(f'<path d="M{left},{Y(y):.2f} H{right}" stroke="#e6eaed"/><text x="{left-9}" y="{Y(y)+4:.2f}" text-anchor="end" font-size="12">{y:.4f}</text>')
 parts.append(f'<path d="M{left},{Y(0):.2f} H{right}" stroke="#89949c"/>')
 for t in (0,16,32,48,64,80,96,112,128):parts.append(f'<text x="{X(t):.2f}" y="{bottom+20}" text-anchor="middle" font-size="12">{t}</text>')
 # Draw the primary line last so an exact overlap remains legible; the underlying data expose every integer step.
 for k in reversed(names):
  v=vals[k];path=f'M{X(v[0][0]):.2f},{Y(v[0][1]):.2f} '+ ' '.join(f'H{X(t):.2f} V{Y(y):.2f}' for t,y in v[1:]);dash=' stroke-dasharray="5 3"' if k=='only_ordinary' else '';parts.append(f'<path d="{path}" fill="none" stroke="{names[k][1]}" stroke-width="{2.5 if k=="adaptive" else 2}"{dash}/>')
 parts.append('<text x="834" y="393" font-size="13" text-anchor="end">可用环境步数（含共同练习、追加试验、最终确认）</text>')
 for j,(n,(title,color)) in enumerate(names.items()):
  pos=44+j*210;parts.append(f'<path d="M{pos} 418 h23" stroke="{color}" stroke-width="3"/><text x="{pos+30}" y="422" font-size="12">{html.escape(title)}</text>')
 parts.append('</g></svg>')
 with (H/'budget_curves.svg').open('x',encoding='utf8') as f:f.write(''.join(parts))
if __name__=='__main__':main()

