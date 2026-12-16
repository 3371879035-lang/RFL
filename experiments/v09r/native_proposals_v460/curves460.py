"""Event-time plot of real field retentions; does not run the learner or simulator."""
from pathlib import Path
import csv,json,sys,numpy as np
def main(field,rep):
    arms=[('fixed',0,'adaptive',0,'#194e7a'),('native',1,'adaptive',0,'#c04c24'),('native',1,'adaptive_sealed',1,'#687186'),('native',1,'ordinary',4,'#008269')]
    ch=['固定清单·真读','自主提案·真读','自主提案·同费封存','自主提案·普通补练'];sr=np.zeros((4,2,926));N=0
    result=json.loads((rep/'results.json').read_text('utf8'))
    for f in sorted(field.glob('w_*/data_*.npz')):
        with np.load(f) as z:
            if not z.files:continue
            acts=z['actions'];future=z['future'];ii=np.arange(len(acts));N+=len(ii)*3
            for ki,(nm,src,ar,arm,color) in enumerate(arms):
                for m in (0,2,4):
                    cp=acts[:,m,src,arm];C=cp[:,:,-1];G=np.stack([future[ii,m,src,cp[:,k,6]].mean(1) for k in range(3)],1);d=np.diff(np.column_stack((np.zeros(len(ii)),G)),axis=1)
                    for j in range(3):np.add.at(sr[ki,0],C[:,j],d[:,j])
                    hit=np.where(np.logical_and.accumulate((G>=1/32)[:,::-1],axis=1)[:,::-1],C,925).min(1)
                    np.add.at(sr[ki,1],hit[hit<925],1)
    sr=np.cumsum(sr,axis=2)[:,:,:925]/N;sr[:,0]*=1000;sr[:,1]*=100
    for ki,(nm,_,ar,__,___) in enumerate(arms):
        v=result['mean'][f'paired/{nm}/{ar}'];assert abs(sr[ki,0].mean()-v['A_area'])<1e-9 and abs(sr[ki,0,-1]-v['A_final'])<1e-9 and abs(sr[ki,1,-1]-100*v['reached'])<1e-9
    with (rep/'common_step_curve.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['steps']+[nm+'_'+ar+'_'+k for nm,_,ar,__,___ in arms for k in ('A_effect_x1000','sustained_pct')])
        for t in range(925):w.writerow([t,*sr[:,:,t].ravel().tolist()])
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="900" height="570" viewBox="0 0 900 570"><rect width="100%" height="100%" fill="white"/><g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif" fill="#1b2f3b">']
    def txt(x,y,t,size=13):svg.append(f'<text x="{x}" y="{y}" font-size="{size}">{t}</text>')
    txt(43,32,'V460｜把试错步数算进去以后',23);txt(43,57,'260 条未见任务流 × 两种条件；三个初始化取均值。曲线只在整套方案实际获准时变化。',14)
    for j,(nm,s,ar,a,color) in enumerate(arms):
        x=46+210*j;svg.append(f'<path d="M{x} 82 h26" fill="none" stroke="{color}" stroke-width="3"/>');txt(x+32,87,ch[j],13)
    for k,(y0,y1,title) in enumerate(((131,278,'A：留出普通应用相对原案效应 ×1000'),(356,503,'持续有改善的处境（%）'))):
        mx=float(np.ceil(sr[:,k].max()));mn=min(0,float(np.floor(sr[:,k].min())));X=lambda t:73+775*t/924;Y=lambda v:y1-(v-mn)/(mx-mn)*(y1-y0)
        txt(44,y0-12,title,15)
        for v in np.linspace(mn,mx,5):
            y=Y(v);svg.append(f'<path d="M73 {y:.1f} H848" stroke="#e0e6eb"/>');txt(36,y+4,f'{v:g}',12)
        for t in [0,200,400,600,800,924]:
            x=X(t);svg.append(f'<path d="M{x:.1f} {y0} V{y1}" stroke="#edf0f3"/>');txt(x-9,y1+19,str(t),12)
        for j,(_,__,___,a,col) in enumerate(arms):
            v=sr[j,k];path=f'M73 {Y(v[0]):.2f} '+ ' '.join(f'H{X(t):.2f} V{Y(v[t]):.2f}' for t in np.flatnonzero(np.diff(v))+1)+ ' H848';svg.append(f'<path d="{path}" fill="none" stroke="{col}" stroke-width="2"/>')
    txt(337,551,'累计实际交互步数（含未通过的试验与验证）',14);svg.append('</g></svg>')
    with (rep/'common_step_curve.svg').open('x',encoding='utf8') as f:f.write('\n'.join(svg))
if __name__=='__main__':main(*[Path(a) for a in sys.argv[1:]])
