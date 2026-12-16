from pathlib import Path
from collections import Counter
import sys,pickle,gzip,json,shutil,zipfile,hashlib,numpy as np
P=Path(__file__).resolve().parent;A=P.parent/'inquiry_value_v402';sys.path.insert(0,str(A))
def j(p):return json.loads(p.read_bytes())
def raw(d,k):
 rr={};rf={};cx={}
 for z in map(json.loads,gzip.open(d/'paths.jsonl.gz','rt',encoding='utf8')):
  if z[0]!=k:continue
  if z[2]=='episode':rr[z[3]]=dict(bit=z[8],tr=z[9],sub=z[10])
  if z[2]=='edit':rr[z[3]]=dict(bit=z[11],tr=z[12],sub=z[13])
  if z[2]=='ref':rf[z[3]]=z[6][7]
  if z[2]=='context':cx[z[3]]=z
 with np.load(d/'public_before.npz') as f:pub=f[k+'_x']
 return rr,rf,cx,pub
def acts(stream,r,n):
 s=r['sub'];tr=r['tr'];did=[v[2] for v in tr];assert s[4]==stream.early;n['early_requests']+=1
 for t in range(5,len(s)):assert stream.next(t,tr[t][0]+[tr[t][1]],s[:t],did[:t],tr[4][0])==s[t];n['later_requests']+=1
def main():
 inp=P/sys.argv[1];comp=P/sys.argv[2];fit=P/sys.argv[3];out=P/sys.argv[4];out.mkdir();S=j(inp/'start.json')['cfg']['sources'];wire=S==[3];nums=Counter()
 for n in ('process403.py','component403.py','adapter403.py'):shutil.copyfile(P/n,out/n)
 for n in ('actor402.py','program402.py','hypothesis402.py','receipt402_r2.py','policy400.py','policy401.py'):shutil.copyfile(A/'feedback_v402'/n,out/n)
 sys.path.insert(0,str(out));from adapter403 import Model
 for i in S:
  base=out/str(i);base.mkdir();shutil.copyfile(fit/f'{i}.pkl',base/'component.pkl')
  def snap(n):
   with (inp/str(i)/(n+'.pkl')).open('rb') as f:return pickle.load(f)
  last=snap('last');old=snap('last' if wire else 'min10')
  for k in 'UT':
   d=base/k;d.mkdir()
   for name in ('early.npz','actor.pkl'):shutil.copyfile(A/'feedback_v402'/str(i)/k/name,d/name)
   for nm,src in [('last',last),('component_core',old)]:
    with (d/(nm+'.pkl')).open('xb') as f:pickle.dump({n:src[k][n] for n in ('store','cal','beta','default')},f,protocol=5)
   model=Model(out,i,k)
   for fold in sorted((inp/str(i)).glob('*_blind')):
    r,ref,ctx,X=raw(fold,k);data=j(fold/(k+'_cases.json'));cases={z['h']:z for z in data['failures']}
    for episode in data['samples']:
     h=episode['h'];g,b,legal=ctx[h][5],ctx[h][6],ctx[h][8];ep=model.begin(X[h],b,g,legal);obs=r[episode['sid']];acts(ep.enact(),obs,nums);invest=ep.after(obs);nums['task']+=1;assert (invest is None)==(h not in cases)
     if invest is None:continue
     z=cases[h]
     for t in (0,1):
      v=z['Q'][t]['verified'];q=invest.ask(uniform=z['randoms'][t]);assert [q['plan'],q['coordinate'],q['sign']]==[v['j'],v['c'],v['s']] and np.allclose(q['distribution'],v['prior']);rs,l,ri=v['receipt'];sig,pp=invest.receive(ref[rs],r[l],r[ri]);assert sig==v['observed'] and np.allclose(pp,v['updated'])
     p=invest.nominate();rs,l,ri=z['confirm']['verified'];s=invest.retain(p,ref[rs],r[l]['bit'],r[ri]['bit']);assert p==z['nom']['verified'] and s==z['keep']['verified'];acts(ep.enact(s),r[z['heldids'][0][1+s]],nums);nums['two_questions_and_whole_confirmed']+=1
   model=Model(out,i,k,'component_core')
   for fold in sorted((comp/str(i)).glob('*_blind')):
    r,ref,ctx,X=raw(fold,k);rec=j(fold/(k+'_records.json'))
    for z in rec:
     h=z['h'];g,b,legal=ctx[h][5],ctx[h][6],ctx[h][8];ep=model.begin(X[h],b,g,legal);obs=r[z['sid']];acts(ep.enact(),obs,nums);inv=ep.after(obs);assert (inv is not None)==('c' in z);nums['component_task']+=1
     if inv is None:continue
     # Uniform proposal used only if scores completely tie. Replaying the committed draw in this case is legitimate; strict learned ranking still examined by native audit.
     q=inv.ask(uniform=(z['j'],z['c']));assert (q['plan'],q['coordinate'],q['sign'])==(z['j'],z['c'],z['prior_sign']);rs,l,ri=z['first'];sig,pp=inv.receive(ref[rs],r[ri],r[l]);assert sig==z['seen'] and np.allclose(pp,z['post'])
     ev=inv.propose_component(random_choice=z.get('draw',0),method='factual');assert (ev is not None)==('alts' in z)
     if ev is None:continue
     state=z['alts'][ev.ri];assert ev.ri==z['q']['factual'] and ev.row['u']==state['u'];meas=state['tests'][0];ff=[r[s] for s in meas['ids']];p=ev.nominate(ref[meas['ref']],ff);cf=z['con']['factual'];a0,a1=[r[sd] for sd in cf['ids']];s=ev.retain(ref[cf['ref']],a0['bit'],a1['bit']);assert p==z['nom']['factual'] and s==z['kept']['factual']
     for ii,trace in enumerate(ff):acts(ev.enact(ii),trace,nums)
     acts(ev.enact(p),a1,nums);acts(ev.enact(s),r[state['future'][0]['ids'][s]],nums);nums['component_confirmed']+=1
 md='''# 可运行的 V403
本包用于离线可信本地权重，推理只需 NumPy。不要反序列化外来的 pickle。
将解压目录加入 Python 搜索路径。from adapter403 import Model；model=Model(目录,来源编号,"U"或"T")；task=model.begin(公开前缀,普通早期动作,目标,合法动作掩码)。task.enact(slot) 返回整套程序的 .early 和 .next(clock,公共帧,已提交,已执行,起始帧)。inc=task.after(实际任务经历)；成功返回 None。
失败时 inc.ask() 提出干预方案、时刻、状态量、方向及预测概率。以新扰动配对实试该方案和原方案，inc.receive(实际参照终局,尝试轨迹,原轨迹) 读入结果，再问第二题。随后 inc.nominate()，换扰动与原方案对试，inc.retain(...) 才决定留下什么。成功不调用调查。
要复现部分归因测试，使用 Model(目录,来源,轨道,"component_core")，其上游取约10分钟的快照。首题真实测过后，用 inc.propose_component() 从先前实际不同的请求中挑一个；为空表示该族无法归因，而不是证明没有原因。component.enact(0/1/2/3) 分别为原方案、替代、插入单项、撤销单项；四者亲自实试后 component.nominate(参照终局,四条轨迹)，最后独立确认后调用 component.retain(参照终局,原结果,提名结果)。所有新策略真实行动只能见当前公开历史。这个模拟器的接口和有限假设语言并不是通用强化反馈学习完成。'''
 (out/'README.md').write_text(md,encoding='utf8');(out/'replay.json').write_text(json.dumps(nums),encoding='utf8');target=P/(out.name+'.zip')
 with zipfile.ZipFile(target,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
  for f in sorted(q for q in out.rglob('*') if q.is_file() and '__pycache__' not in q.parts):z.write(f,f.relative_to(out))
 with zipfile.ZipFile(target) as z:assert z.testzip() is None
 print(target,target.stat().st_size,hashlib.sha256(target.read_bytes()).hexdigest(),dict(nums))
if __name__=='__main__':main()

