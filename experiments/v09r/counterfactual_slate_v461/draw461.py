from pathlib import Path
import numpy as np,sys
def draw(out):
    d=np.loadtxt(out/'common_steps.csv',delimiter=',',skiprows=1).T;t=d[0]
    cols=['#165f82','#bc4d26','#777a91','#09806b'];labs=['直接前三·真读','可检验清单·真读','可检验清单·同费封存','可检验清单·普通补练']
    svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 570" width="920" height="570"><rect width="100%" height="100%" fill="white"/><g font-family="Microsoft YaHei, sans-serif" fill="#183341">']
    def txt(x,y,s,size=13):svg.append(f'<text x="{x}" y="{y}" font-size="{size}">{s}</text>')
    txt(40,31,'V461｜一份事前说得清的备选，能否更早用对？',22);txt(40,56,'三份固定初始化均值；曲线只在实际采用整套方案后变化。环境窗口的不确定性见配对结果表。',13)
    for j,lab in enumerate(labs):
        x=40+221*j;svg.append(f'<path d="M{x} 80 h22" fill="none" stroke="{cols[j]}" stroke-width="3"/>');txt(x+27,85,lab)
    for k,(lo,hi,label) in enumerate(((131,275,'普通用途的相对外部效应 ×1000'),(351,498,'已经达到并保持改善的处境（%）'))):
        val=d[1+k::2];vmin=min(0,np.floor(val.min()));vmax=max(vmin+1,np.ceil(val.max()))
        X=lambda s:76+s*804/924;Y=lambda v:hi-(v-vmin)*(hi-lo)/(vmax-vmin);txt(40,lo-13,label,15)
        for v in np.linspace(vmin,vmax,5):
            y=Y(v);svg.append(f'<path d="M76 {y:.1f} H880" stroke="#dce4e9"/>');txt(36,y+4,f'{v:g}',12)
        for tick in (0,200,400,600,800,924):
            x=X(tick);svg.append(f'<path d="M{x:.1f} {lo} V{hi}" stroke="#e8ecef"/>');txt(x-9,hi+20,str(tick),12)
        for j,v in enumerate(val):
            path=f'M76 {Y(v[0]):.2f} '+' '.join(f'H{X(t[s]):.2f} V{Y(v[s]):.2f}' for s in np.flatnonzero(np.diff(v))+1)+' H880'
            svg.append(f'<path d="{path}" fill="none" stroke="{cols[j]}" stroke-width="2"/>')
    txt(265,550,'累计实际交互步数（从取得共同经历起，包含失败试验与验证）',14);svg.append('</g></svg>')
    with (out/'common_steps.svg').open('x',encoding='utf8') as f:f.write('\n'.join(svg))
if __name__=='__main__':draw(Path(sys.argv[1]))
