"""Post-run diagnostic, reads only. No model fitting, no trajectory collection."""
from results429 import P,read,save,arm,sha
import gzip,json
import numpy as np
def main():
 a=read(P/'blind1'/'audit.json');rr=[]
 for i in range(8):
  f=P/'blind1'/f'verified_{i}.json.gz';assert sha(f)==a['workers'][i]['sha']
  with gzip.open(f,'rt',encoding='utf8') as g:rr.extend(r for r in json.load(g) if r['stratum']==1 and r['tie'])
 y=np.array([[h[0] for h in r['halves']] for r in rr]);oo=np.array([r['observed8'] for r in rr]);same=oo[:,0]==oo[:,1];samescore=oo[:,0]//16==oo[:,1]//16
 assert np.all(oo[:,0]%16//4==oo[:,1]%16//4) and np.all((oo[:,0]%4==oo[:,1]%4)==same)
 T,C=[np.array([arm(r,k)[1] for r in rr]) for k in ('fixed_target','fixed_contrast')];ch=T!=C;nn=ch&(y.sum(1)!=0);new=np.array([r['route']['adaptive'] for r in rr]);good=(2*new-1)*(C-T)*y.sum(1)
 pred=np.array([r['opportunity']['paths_decide_differently'][r['base8']] for r in rr])
 has=np.array([r['process_status'] in ('supports_H1','supports_H2') for r in rr])
 cells={}
 for label,m in [('全部',np.ones(len(rr),bool)),('第八次两法相同净分、相同终态',same),('第八次两法相同净分、不同终态',~same&samescore),('第八次两法净分不同',~samescore),('早期过程支持一个猜想',has),('早期过程未分辨',~has)]:
  cells[label]=dict(n=int(sum(m)),decisions_differ=int(sum(m&ch)),decisions_and_measured_outcomes_differ=int(sum(m&nn)),both_eval_halves_nonzero_same_sign=int(sum(m&ch&(y[:,0]*y[:,1]>0))),both_eval_halves_opposite=int(sum(m&ch&(y[:,0]*y[:,1]<0))),new_chose_better=int(sum(m&(good>0))),new_chose_worse=int(sum(m&(good<0))),predicted_different_fraction=float(pred[m].mean()) if np.any(m) else None)
 assert sum(x['n'] for x in list(cells.values())[1:4])==len(rr)
 save(P/'signal_path.json',dict(post_hoc=True,read_only=True,source=sha(P/'blind1'/'audit.json'),cells=cells))
 t=['# 第八次实践究竟让模型看到不同东西了吗？','', '这是在主分析之后，用同一份原始复核记录作的定位，不是另一次实验。t8的原法和扰动完全相同，实验台分别运行目标与另一整套改法。两臂各自再看同一次目标确认，仍不向各自公开另一条反馈。','', '|主组按实测分层|案例|两路最后决定不同|且后32次净效果有差|其中两批各16次均非零同向|新选择较好 / 较差|','|---|---:|---:|---:|---:|---:|']
 for k,v in cells.items():t.append(f"|{k}|{v['n']}|{v['decisions_differ']}|{v['decisions_and_measured_outcomes_differ']}|{v['both_eval_halves_nonzero_same_sign']}|{v['new_chose_better']}/{v['new_chose_worse']}|")
 t+=['','前三个第八次分层互斥；最后两个是对同一主组按此前过程判别另行切分。净分和终态相同只代表**当前读法所用的这两个读数**相同，不是整条轨迹相同。即使都得到零分，读到“目标没变化”和“另一套方案没变化”也不是同一条证据；不能把两条路径因此做出的不同决定一概视为错。两批均支持只指有限验证，不是真因标签。']
 with (P/'SIGNAL.md').open('x',encoding='utf8') as f:f.write('\n'.join(t)+'\n')
 print(cells)
if __name__=='__main__':main()
