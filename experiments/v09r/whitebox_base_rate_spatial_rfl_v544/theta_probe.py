from history_lock import *
import os,numpy as np
home=Path(r'D:\智能驾驶感知与决策仿真\DriverLearner\.local')
sys.path.insert(0,str(home/'lib'))
os.environ.update(HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',HF_HOME=str(here/'hf'))
import torch as t
from theta import WeightSpacePipeline,ThetaModel,ThetaConfig
from theta.pipeline_weight_space import PIPELINE_CONFIG
from safetensors.torch import load_file
t.set_num_threads(4)
p=home/'theta-200M';ck=p/'model/model.safetensors'
assert sha(ck)=='b0cf54a408762e83673edb3308c3c2f752a840911eecf8090d5d78cdd1c12bbc'
with t.device('meta'):model=ThetaModel(ThetaConfig(**json.loads((p/'model/config.json').read_text())))
model.load_state_dict(load_file(ck),strict=True,assign=True)
pipe=WeightSpacePipeline(model=model.eval().requires_grad_(False),**PIPELINE_CONFIG)
desc={}
for u in json.loads((p/'descriptors.json').read_text()):
 f=p/(u['name']+'.f16');assert sha(f)==u['sha256']
 desc[u['name']]=t.frombuffer(bytearray(f.read_bytes()),dtype=t.float16).float()
results=dict(checkpoint=sha(ck),params=sum(x.numel() for x in model.parameters()))
def metric(a,b):
 a=a.flatten().double();b=b.flatten().double()
 return [float((a-b).norm()),float((a-b).norm()/a.norm()),float(t.cosine_similarity(a,b,0))]
for method in ['shared_fc2_proxy','zero_control']:
 rows={};latent=[];weights=[]
 for j in range(3):
  for a in 'rsdx':
   net=t.nn.Module()
   for key,n,m in [('q',39,64),('t',86,64),('z',192,128),('o',128,15)]:setattr(net,key,t.nn.Linear(n,m))
   data={k:t.from_numpy(v) for k,v in np.load(old/'dev'/f'{j}{a}2.npz').items()}
   net.load_state_dict(data)
   if not rows:
    try:pipe.encode(net)
    except ValueError as exc:results['native']=str(exc)
   lape={k:desc['fc2.'+k.split('.')[-1]]*(method!='zero_control') for k in data}
   e=pipe.encode(net,lape=lape,batch_size=4)
   b=pipe.decode(e,lape=lape,batch_size=4).state_dict
   flat=lambda d:t.cat([d[k].flatten() for k in data])
   v=flat(data);weights.append(v)
   latent.append(t.stack(e.latents).float().flatten())
   rows[str(j)+a]=dict(net=metric(v,flat(b)),layers={k:metric(data[k],b[k]) for k in data})
   print(method,j,a,rows[str(j)+a]['net'],flush=True)
 def dist(arr):
  d=t.cdist(t.stack(arr),t.stack(arr))
  return {k:float(np.mean([float(d[i,j]) for i in range(12) for j in range(i) if cond(i,j)])) for k,cond in [('same_seed_diff_arm',lambda i,j:i//4==j//4),('diff_seed_same_arm',lambda i,j:i%4==j%4),('diff_both',lambda i,j:i%4!=j%4 and i//4!=j//4)]}
 results[method]=dict(rows=rows,latent=dist(latent),weights=dist(weights),dim=len(latent[0]))
 np.save(method+'.npy',t.stack(latent).numpy())
 Path('theta.json').write_text(json.dumps(results,indent=1))
