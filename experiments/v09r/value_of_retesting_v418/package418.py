from audit418 import *
import zipfile,tempfile,subprocess
def build(o):
 ss=read(o/'start.json');wire=ss['wire'];audit=read(o/'audit.json');xs=[]
 for r in audit['workers']:
  with gzip.open(o/'stored'/f"{r['i']}.json.gz",'rt',encoding='utf8') as f:xs.extend(json.load(f))
 def val(r,j):return 0 if j<0 else r['Y16'][j]/16
 pool=[r for r in xs if any(t['group']=='optional' for t in r['events'])];examples=[]
 for sign in (1,-1):
  row=next((r for r in pool if sign*(val(r,r['locks']['optional'])-val(r,r['locks']['optional_mask']))>0),None)
  if row is not None:examples.append(row)
 if not examples:examples=[next(iter(pool),xs[0])]
 export=[]
 for r in examples:
  folder=o/'capture'/str(r['i'])/f"window_{r['w']}_{r['k']}";raw=read(folder/'records.json')['rows'][r['u']];wi=int(r['u'].split(':')[0]);R,_,_,_=frames(folder,r['k']);tr=R[wi][r['k'],raw['first'][0]][0][9];pubr={n:raw[n] for n in ('g','opts','q','a','b','base')};pubr['f']={n:raw['f'][n] for n in ('pre','other')}
  for name,key in [('one','q'),('two','a'),('three','b')]:
   j=raw[key];pubr[name]={w:{str(j):entry(raw[name],j,w)} for w in ('y','loc')}
  hist=[]
  for t in r['events']:
   if t['group'] not in ('common','optional'):continue
   j=r['tar'][t['s']];z=raw['tours'][f"{3+t['dep']}:{j}"];hist.append(dict(side=t['s'],receipt=rec(z,j)+entry(z,j,'event')[:8],chosen=t['decision'],hidden=t['mask']))
  export.append(dict(trace=tr,root=pubr,history=hist))
 fit=F/('wire_fit' if wire else 'fit1');fs=read(fit/'exit.json')['folds'];name=F/('wire_component.zip' if wire else 'feedback418.zip')
 with zipfile.ZipFile(name,'x',compression=zipfile.ZIP_DEFLATED) as z:
  for n in ('replay418.py','actor418.py'):z.write(F/n,n)
  z.write(Q/'adapter417.py','adapter417.py');z.write(Q.parent/'whole_hypotheses_v414'/'features414.py','features414.py');z.write(weights417(False),'embed.npz');z.write(fit/'critic.npz','critic.npz')
  for j,g in enumerate(fs):z.write(fit/g['best']['path'],f'fold{j}.npz')
  z.writestr('example.json',encode_json(export));z.writestr('README.txt','Use Python with NumPy. Run python -B replay418.py. Public pretrial inputs plus genuine visible receipts. The example replays the per-case learner, not an independent rollout, a new blind evaluation or the global budget auction.')
 with tempfile.TemporaryDirectory() as td:
  with zipfile.ZipFile(name) as z:z.extractall(td)
  s=subprocess.run([sys.executable,'-B',str(Path(td)/'replay418.py')],cwd=td,capture_output=True,text=True,check=True)
 dump(o/'portable.json',dict(sha=sha(name),cases=[{k:r[k] for k in ('i','k','w','u')} for r in examples],replay=json.loads(s.stdout)));print('portable',len(examples),name.stat().st_size)
if __name__=='__main__':build(F/sys.argv[1])

