from pathlib import Path
from collections import Counter
import sys,json,pickle,gzip,zipfile,hashlib,shutil,numpy as np
P=Path(__file__).resolve().parent;up=P.parent/'testable_process_v403'/'feedback_v403'
def j(p):return json.loads(p.read_bytes())
def pk(p):
 with p.open('rb') as f:return pickle.load(f)
def save(p,z):
 with p.open('xb') as f:pickle.dump(z,f,protocol=5)
def read(d,k):
 rr={};rf={};cx={}
 for z in map(json.loads,gzip.open(d/'paths.jsonl.gz','rt',encoding='utf8')):
  if z[0]!=k:continue
  if z[2]=='episode':rr[z[3]]=dict(bit=z[8],tr=z[9],sub=z[10])
  if z[2]=='edit':rr[z[3]]=dict(bit=z[11],tr=z[12],sub=z[13])
  if z[2]=='ref':rf[z[3]]=z[6][7]
  if z[2]=='context':cx[z[3]]=z
 with np.load(d/'public_before.npz') as a:xx=a[k+'_x']
 return rr,rf,cx,xx
def replay(act,v,ct):
 tr=v['tr'];sub=v['sub'];did=[z[2] for z in tr];assert act.early==sub[4];ct['early']+=1
 for t in range(5,len(sub)):assert act.next(t,tr[t][0]+[tr[t][1]],sub[:t],did[:t],tr[4][0])==sub[t];ct['requests']+=1
def main():
 run,training,fit,ordinary,out=[P/v for v in sys.argv[1:6]];out.mkdir();S=j(run/'start.json')['cfg']['sources'];assert j(run/'exit.json')['complete'] and j(ordinary/'exit.json')['complete'];ct=Counter()
 for v in up.glob('*.py'):shutil.copyfile(v,out/v.name)
 for n in ('adaptive404.py','inquire404.py','reuse404.py','public404.py','adapter404.py'):shutil.copyfile(P/n,out/n)
 sys.path.insert(0,str(out));from adapter404 import Model
 banks=pk(training/'banks.pkl');shutil.copyfile(fit/'model.pkl',out/'public_model.pkl');ad=j(fit/'admission.json')
 for i in S:
  base=out/str(i);base.mkdir();shutil.copyfile(up/str(i)/'component.pkl',base/'component.pkl');pol=pk(run/str(i)/'last.pkl')
  for k in 'UT':
   d=base/k;d.mkdir()
   for nm in ('actor.pkl','early.npz','component_core.pkl'):shutil.copyfile(up/str(i)/k/nm,d/nm)
   save(d/'practice.pkl',pol[k]);save(d/'experience.pkl',banks[i][k]);save(d/'admitted.pkl',{n:ad[f'{i}:{k}'][n]['admit'] for n in ('rich','struct')})
   model=Model(out,i,k)
   for fold in sorted((run/str(i)).glob('*_blind')):
    rs,rf,cx,xx=read(fold,k)
    for z in j(fold/(k+'_cases.json'))['samples']:
     h=z['h'];ctx=cx[h];goal,b,legal=ctx[5],ctx[6],ctx[8];ep=model.task(xx[h],b,goal,legal);orig=rs[z['sid']];replay(ep.enact(0),orig,ct);ins=ep.after(orig);assert (ins is not None)==('j' in z);ct['ordinary_diagnostic_branch']+=1
     if ins is None:continue
     q=ins.ask(uniform=z['draw0']);assert [q['plan'],q['coordinate'],q['sign']]==[z['j'],z['c'],z['sg0']];r0,l,r=z['first'];yy,pr=ins.receive(rf[r0],rs[r],rs[l]);assert yy==z['seen'] and np.allclose(pr,z['post']);e=model.localize(ins);assert (e is not None)==('q' in z)
     if e is None:continue
     def paths(idx,r):
      actual=[rs[n] for n in r['ids']]
      for p,v in enumerate(actual):replay(e.enact(idx,p),v,ct)
      return actual
     assert np.allclose(e.exam.prior()[:,0],z['pr']);zz=z['first_test'];which,after=e.first(rf[zz['ref']],paths(0,zz));assert which==z['q']['active'] and np.allclose(after[:,0],z['read1']['active'])
     zz=z['second'][str(which)];kk,p,mu,dist=e.second(rf[zz['ref']],paths(which,zz));assert [kk,p]==[z['loc']['active'],z['nom']['active']] and np.isclose(mu,z['mu']['active']) and np.allclose(dist[:,0],z['pred']['active']);zz=z['con']['active'];oo,nom=[rs[v] for v in zz['ids']];replay(e.enact(kk,p),nom,ct);act,val=e.confirm(rf[zz['ref']],oo,nom);assert act==z['keep']['active'] and np.isclose(val,z['margin']['active']);replay(e.enact(kk,act),rs[z['held'][kk][0]['ids'][act]],ct);ct['eligible_full_loop']+=1
   for fold in sorted((ordinary/str(i)).glob('*_blind')):
    rs,rf,cx,xx=read(fold,k)
    for z in j(fold/(k+'_cases.json')):
     h=z['h'];ctx=cx[h]
     for n in ('base','rich','struct','admitted_rich','admitted_struct','nearest','uniform'):
      ii,action,_,es=model.ordinary(xx[h],ctx[6],ctx[5],ctx[8],n,z['draw']);assert ii==z['p'][n] and [v['donor'] for v in es]==[v['donor'] for v in z['es']];replay(action,rs[z['ids'][str(ii)]],ct)
     ct['new_public_ordinary']+=1
 (out/'replay.json').write_text(json.dumps(ct),encoding='utf8');(out/'README.md').write_text('''# V404 本地 NumPy 推理包
解压后把目录加入 sys.path。使用可信本地 pickle。from adapter404 import Model；model=Model(目录,个人历史库编号,"U"或"T")。
(1) model.task(当前公开前缀x,原始普通动作b,目标g,合法动作legal)，task.enact(0) 执行默认整套；task.after(实际公开轨迹) 成功返回 None。失败先用返回的 inv.ask() 提出局部假设，在新扰动配对实试替代和原整套，把实际参照终局、替代及原轨迹传给 inv.receive。exp=model.localize(inv)，无可操作的早期差异则为 None。对最早候选0，用 exp.enact(0,p) 的 p=0..3 实跑原、替代、插入、撤回。exp.first(参照终局,四条实测轨迹) 指出第二次重复或改查的候选。再亲自跑这四个操作，exp.second(...) 提名候选位置及整套，独立试后 exp.confirm(参照,原轨迹,被提名轨迹) 决定留不留。
(2) model.ordinary(x,b,g,legal) 是另行验证的新普通任务入口，不先看本局失败。返回 (方案编号,可执行控制器,各组选择,过去案例来源)。.early / .next(...) 即逐步动作。如果此个人历史库的候选策略在独立新任务上未过真实配对，部署默认保持同预算训练的普通父策略。
两入口分别实测，不冒称已在同一自然流把两者串起来或完成通用强化反馈学习。包内不含模拟器或未来答案。''',encoding='utf8');tar=P/(out.name+'.zip')
 with zipfile.ZipFile(tar,'x',zipfile.ZIP_DEFLATED,compresslevel=4) as z:
  for f in sorted(a for a in out.rglob('*') if a.is_file() and '__pycache__' not in a.parts):z.write(f,f.relative_to(out))
 with zipfile.ZipFile(tar) as z:assert z.testzip() is None
 print(tar,tar.stat().st_size,hashlib.sha256(tar.read_bytes()).hexdigest(),ct)
if __name__=='__main__':main()
