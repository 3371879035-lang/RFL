from pathlib import Path
import json,sys,pickle,shutil,zipfile,hashlib
from collections import Counter
import numpy as np
from export404 import read,replay
P=Path(__file__).resolve().parent
def j(p):return json.loads(p.read_bytes())
def main():
 base,fit,run,out=[P/a for a in sys.argv[1:5]];assert j(run/'exit.json')['complete'];shutil.copytree(base,out);ct=Counter()
 for n in ('recipient404.py','recipient_adapter404.py'):shutil.copyfile(P/n,out/n)
 for a,b in [('decision.pkl','recipient_head.pkl'),('hypotheses.pkl','donor_questions.pkl')]:shutil.copyfile(fit/a,out/b)
 sys.path.insert(0,str(out));from recipient_adapter404 import Recipient
 for i in j(run/'start.json')['sources']:
  for k in 'UT':
   m=Recipient(out,i,k)
   for d in sorted((run/str(i)).glob('*_blind')):
    rr,rf,cx,xx=read(d,k)
    for r in j(d/(k+'_cases.json')):
     h=r['h'];ctx=cx[h];t=m.begin(xx[h],ctx[6],ctx[5],ctx[8]);assert t.base==r['b'] and t.parent==r['pa'] and bool(t.wants_trial)==bool(r['edit']);ct['new_recipient']+=1
     if t.wants_trial:
      assert t.template['donor']==r['edit']['donor'] and list(t.rule)==r['rule'];q=r['pilot'];v=[rr[a] for a in q['ids']]
      for n,z in enumerate(v):replay(t.enact(n),z,ct)
      choice,means,meas=t.after_practice(rf[q['ref']],v);assert choice==r['picks'] and meas==r['v'] and all(np.allclose(a,r['means'][n]) for n,a in means.items());v=choice['current'];ct['real_confirmed_recipient']+=1
     else:v=0
     for q in r['eval']:replay(t.enact(v),rr[q['ids'][v]],ct)
 (out/'recipient_replay.json').write_text(json.dumps(ct),encoding='utf8');(out/'RECIPIENT.md').write_text('''# 可选的“先亲试再采用”普通任务入口
from recipient_adapter404 import Recipient。agent=Recipient(目录,个人来源,轨道)，task=agent.begin(公开前缀,普通动作,目标,合法动作)。
wants_trial 为假时直接执行 task.enact(0)。为真时，task.template 给出捐赠这条改法的历史经历、被替换的请求和时机；task.rule 是想在这次受体检验的历史局部预期（时刻、量、方向）。在相同练习扰动上实际执行 task.enact(0/1/2)，分别为强普通默认、历史改法的同一父方案、完整改法。用 task.after_practice(真实参照终局,[三条实际公开轨迹]) 得出各对照的去留选择、条件预期与实测。以 choices["current"] 的完整程序去下一次实践。该试验是付费的模拟器分支，不适用于真环境可无成本复刻的假设。是否优于无试期普通基线以报告实测为准，包不是普适获益承诺。''',encoding='utf8')
 target=P/(out.name+'.zip')
 with zipfile.ZipFile(target,'x',zipfile.ZIP_DEFLATED,compresslevel=4) as z:
  for f in sorted(v for v in out.rglob('*') if v.is_file() and '__pycache__' not in v.parts):z.write(f,f.relative_to(out))
 with zipfile.ZipFile(target) as z:assert z.testzip() is None
 print(target,target.stat().st_size,hashlib.sha256(target.read_bytes()).hexdigest(),ct)
if __name__=='__main__':main()
