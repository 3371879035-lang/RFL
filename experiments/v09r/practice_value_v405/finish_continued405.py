"""Run fixed post-training measurements once, preserving each command's log and return code."""
from pathlib import Path
import json, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
P=Path(__file__).resolve().parent
def run(log,cmd):
 with (P/(log+'.log')).open('x',encoding='utf8') as f:
  r=subprocess.run([sys.executable,'-B',*cmd.split()],cwd=P,stdout=f,stderr=subprocess.STDOUT)
 if r.returncode:raise RuntimeError((cmd,r.returncode,log+'.log'))
 return {'command':cmd,'returncode':r.returncode}
def primary():
 return [run('audit_final','audit_continued405.py continued audit_final'),run('summary_final','summarize405.py audit_final results_final'),run('opportunity_final','opportunity405.py audit_final opportunity_final')]
def supplement():
 return [run('budget_final_run','budget405.py budget_final_run feedback_v405'),run('budget_final','budget_audit405.py budget_final_run budget_final')]
def portable():
 a=run('pack_final','pack405.py continued feedback_v405')
 with ThreadPoolExecutor(2) as x:
  b=x.submit(supplement);c=x.submit(run,'replay_final','replay405.py continued feedback_v405 replay_final')
  return [a,c.result(),*b.result()]
def main():
 while not (P/'continued'/'exit.json').is_file():time.sleep(4)
 assert json.loads((P/'continued'/'exit.json').read_bytes())['complete']
 with ThreadPoolExecutor(2) as x:
  a=x.submit(primary);b=x.submit(portable)
  out=a.result()+b.result()
 with (P/'finish_continued405.json').open('x',encoding='utf8') as f:json.dump(out,f,indent=2)
 print(out)
if __name__=='__main__':main()

