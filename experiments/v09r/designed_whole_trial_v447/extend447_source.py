"""Fork locked V447 runners only at declared dataset/model/budget parameters; retain independent native captures."""
from pathlib import Path
R=Path(__file__).resolve().parent
def fork(src,dst,rs):
 s=(R/src).read_text(encoding='utf8')
 for a,b in rs:
  assert a in s,a
  s=s.replace(a,b)
 with (R/dst).open('x',encoding='utf8',newline='\n') as f:f.write(s)
fork('world447.py','growth_world447.py',[('44731209;START','44770386;START'),('4100447000000','4490447000000'),('4230447000000','4520447000000'),('4360447000000','4650447000000'),("'trial':7,'blind':8","'trial':8,'blind':4")])
fork('collect447.py','growth_collect447.py',[('from world447 import *','from growth_world447 import *'),('o=ROOT/ph',"o=ROOT/'long_practice'"),("Predictor('boot_model')","Predictor('learned_model')"),("assert ph in ('practice','trial')","assert ph=='trial'"),('4472109+','4477953+'),("files=['world447.py','collect447.py','PROTOCOL.md','MODEL.md']+(['policy447.py','boot_model/lock.json'] if ph=='trial' else [])","files=['growth_world447.py','growth_collect447.py','LONGER.md','policy447.py','learned_model/lock.json']"),('ProcessPoolExecutor(8)','ProcessPoolExecutor(4)')])
fork('fit447.py','growth_fit447.py',[
 ("name='boot_model' if stage=='boot' else 'learned_model';ph=['practice'] if stage=='boot' else ['practice','trial']","assert stage in ('more','replay');name='extended_model' if stage=='more' else 'replay_model';ph=['practice','trial']+(['long_practice'] if stage=='more' else [])"),
 ("('policy447.py','fit447.py','MODEL.md','PROTOCOL.md')","('policy447.py','growth_fit447.py','LONGER.md','learned_model/lock.json')"),
 ("ROOT/'boot_model'","ROOT/'learned_model'"),
 (" for ep in range(1,(40", """ oldn=sum(sum(r['n'] for r in rd(ROOT/ph0/'done.json')['shards']) for ph0 in ('practice','trial'))
 common_ix=ii[(ii<oldn)&~fit]
 nnew=0
 for shard in rd(ROOT/'long_practice'/'done.json')['shards']:
  with np.load(ROOT/'long_practice'/('data_%d.npz'%shard['i'])) as zz:nnew+=sum(hh('fit447:'+str(k))%5!=0 for k in zz['rt'])
 target=int(fit[:oldn].sum())+nnew
 for ep in range(1,(40"""),
 ("order=rng.permutation(ii[fit])","order=rng.permutation(ii[fit]);order=np.r_[order,rng.choice(ii[fit],target-len(order),replace=True)];rng.shuffle(order);assert len(order)==target"),
 ("ii[~fit],1.","common_ix,1."),("ii[~fit],t","common_ix,t"),
 ("phase=ph,n=len(rt)","phase=ph,training_rows_per_epoch=target,updates_per_epoch=(target+159)//160,scheduled_epochs=28,common_validation_roots=len(set(rt[common_ix])),common_validation_rows=len(common_ix),n=len(rt)")
])
fork('field447.py','growth_field447.py',[
 ('from world447 import *','from growth_world447 import *'),("ROOT/'blind'","ROOT/'long_blind'"),("Predictor('learned_model');old=Predictor('boot_model');uniformnet=Predictor('random_model')","Predictor('extended_model');old=Predictor('learned_model');uniformnet=Predictor('replay_model')"),('44785211+','44791039+'),('ProcessPoolExecutor(8)','ProcessPoolExecutor(6)'),
 ("('world447.py','field447.py','policy447.py','PROTOCOL.md','MODEL.md','MEASURES.md','history447.py','DOSE.md','random_model/lock.json','blind/donors.npz','boot_model/lock.json','learned_model/lock.json')","('growth_world447.py','growth_field447.py','policy447.py','LONGER.md','history447.py','long_blind/donors.npz','replay_model/lock.json','extended_model/lock.json','learned_model/lock.json')"),
 (""" import subprocess
 for cmd,log in ((['dose_collect447.py'],'dose-practice-console.log'),(['dose_fit447.py','uniform'],'dose-fit-console.log')):
  with (ROOT/log).open('x',encoding='utf8') as f:subprocess.run([sys.executable,'-B','-u',*cmd],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
 main()"""," main()")
])
