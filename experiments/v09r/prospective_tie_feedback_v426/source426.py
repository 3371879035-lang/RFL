from pathlib import Path
import sys,os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
P26=Path(__file__).resolve().parent;sys.path.insert(0,str(P26.parent/'discriminating_practice_v425'))
from fit425 import loadall,parents,disposition,kappa,choose_stratum,public_coin
from archive425 import *
def world426(i,o):
 cfg=read(ev.S4/'run1'/'start.json')['cfg'];cfg['starts'].update(practice=801142600000,blind=802142600000);cfg['seed']=42619071;S,lib,ip,e,l=ev.sameC((cfg,o/'capture'),i,None);md,_=front(i);return cfg,S,lib,ip,e,l,md,{k:ev.Learner(ev.V5/'feedback_v405',i,k) for k in 'UT'},{k:ev.oldmodel(i,k) for k in 'UT'}
def emb1(B,d):
 return embed(B,*[np.asarray(d[n])[None,...] for n in ('root','px','stats','s','o','inc')])[0]
def fingerprint(x,rule):
 # Four post-lock or archival trials. Need three actual observations on the same side.
 vis=x[...,3]>0;hit=x[...,12+rule['d']]*rule['ds']>rule['cut'];pos=(vis&hit).sum(-1);neg=(vis&~hit).sum(-1)
 return np.where(pos>=3,0,np.where(neg>=3,1,2)).astype('uint8')
def event(x,rule):
 raw=np.asarray(x)[...,4+rule['e']];return np.where(raw<2,2,np.where(raw==(4 if rule['es']==1 else 2),0,1)).astype('uint8')
def docrule(r):
 s='上升' if r['ds']==1 else '下降';t='高于' if r['es']==1 else '低于';d=f"触发后至多3个可对照时刻，公开通道{r['d']+1}的配对平均变化沿{s}方向超过阈值（tanh(均差/3)的阈值 {r['cut']:.4g}）"
 return dict(H1='四次中至少三次实际观察到：'+d,H2='四次中至少三次有共同观测且未达到上述变化',Hunknown='其余：两类都未达三次，包括触发后无法比较',test=f"首次触发后的第一个共同可见时刻，改法的公开通道{r['e']+1}是否{t}原行动？",outcomes=['是','有共同观测但不是','无可比读数'])
