"""The complete paid curve; differences from old ordinary. SVG + data, no third-party renderer."""
import csv,json
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent; F=json.loads((P/"contract.json").read_bytes())["families"]
names=["score_local","fixed_half","direct"];js=[4,3,2];cols=["#12619b","#9a6327","#25794f"]
v={f:[] for f in F}
for path in (P/"run1/data").glob("*.npz"):
    with np.load(path) as z:
        if int(z["focal"])<0:continue
        y=(z["codes"][0]%2).astype(float)
        gain=np.stack([(y[:,j,:]-y[:,0,:]).cumsum(1).mean(0) for j in js])
        v[F[int(z["fi"])]].append(gain)
raw=[np.mean([np.mean(v[f],axis=0) for f in F[:5]],axis=0),np.mean(v[F[-1]],axis=0)]
cur=[np.column_stack((np.zeros((3,25)),a)) for a in raw]; grp=["original5","three_way_parity"]
out=P/"analysis2"
with (out/"paid_curve.csv").open("x",encoding="utf8",newline="") as z:
    w=csv.writer(z);w.writerow(["scope","all_task_episodes_including_common","score_local_minus_ordinary","fixed_half_minus_ordinary","direct_minus_ordinary"])
    for k,a in enumerate(cur):
        for i in range(67):w.writerow([grp[k],i,*a[:,i]])
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="415" viewBox="0 0 1040 415"><rect width="1040" height="415" fill="#fbfaf6"/><g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif" fill="#20323a">']
def label(x,y,t,size=13,anchor="start",bold=False):
    svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{700 if bold else 400}">{t}</text>')
def line(x1,y1,x2,y2,c,w=1,d=""):
    dash=f' stroke-dasharray="{d}"' if d else ''
    svg.append(f'<path d="M{x1:.2f},{y1:.2f} L{x2:.2f},{y2:.2f}" fill="none" stroke="{c}" stroke-width="{w}"{dash}/>')
label(36,34,"付出同样的试错成本，累计多做成了几局？",23,bold=True);label(36,58,"参照线＝旧网络边做边学；正数表示少失败。前 24 局是各组实做的共同经历，两图纵轴刻度不同。",14)
for k,(title,lims,yticks) in enumerate([("原五类定点任务 · 951 个有失败历史的世界",(-.28,.16),[-.2,-.1,0,.1]),("三因素共同反转 · 192 个世界",(-.5,6.5),[0,2,4,6])]):
    x0=65+505*k;w=440;top=117;height=180
    X=lambda n:x0+n*w/66
    Y=lambda v:top+height-(v-lims[0])*height/(lims[1]-lims[0])
    label(x0,96,title,16,bold=True)
    svg.append(f'<rect x="{x0}" y="{top}" width="{24*w/66:.2f}" height="{height}" fill="#eeefe9"/>')
    for y in yticks:
        line(x0,Y(y),x0+w,Y(y),"#859092" if y==0 else "#d7dcda",1.3 if y==0 else 1)
        label(x0-9,Y(y)+4,f"{y:g}",12,"end")
    for t in [0,24,42,66]:
        line(X(t),top,X(t),top+height,"#d0d5d4",1,"3 5");label(X(t),top+height+19,str(t),12,"middle")
    for j in (1,2,0):
        pts=" ".join(f"{X(t):.2f},{Y(num):.2f}" for t,num in enumerate(cur[k][j]))
        svg.append(f'<polyline points="{pts}" stroke="{cols[j]}" stroke-width="{3 if j==0 else 2}" fill="none"/>')
    label(x0+w/2,340,"从第一局算起的实际任务数",13,"middle")
for i,name in enumerate(["按各方案实际反馈调信任","固定五五开","只用该方案亲试结果"]):
    xx=66+319*i;line(xx,377,xx+35,377,cols[i],3);label(xx+44,382,name,14)
svg.append('</g></svg>')
with (out/"paid_curve.svg").open("x",encoding="utf8") as f:f.write("".join(svg))
