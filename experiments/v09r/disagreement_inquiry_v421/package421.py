from report421 import *
from source421 import V20,Path,targets,rec,entry,encode_json
from audit416 import frames
import zipfile,tempfile,subprocess
def main(o):
 result=read(o/'result.json');pool=loadrows(o);examples={}
 for nm,v in result['arms']['open'].get('examples',{}).items():examples.setdefault((v['source'],v['track'],v['window'],v['case']),nm)
 if not examples:
  v=pool[0];examples[(v['i'],v['k'],v['w'],v['u'])]='wire'
 cases=[]
 for ix,nm in examples.items():
  i,k,w,u=ix;fo=o/'capture'/str(i)/f'window_{w}_{k}';log=read(fo/'records.json');card=log['proposals'][u];r=log['rows'][u];R=frames(fo,k)[0][int(u.split(':')[0])];trace=R[k,r['first'][0]][0][9];root={k:r[k] for k in ('g','q','a','b','opts','base')};root['f']={k:r['f'][k] for k in ('pre','other')}
  for k1,k2 in zip(('one','two','three'),('q','a','b')):
   j=r[k2];root[k1]={f:{str(j):entry(r[k1],j,f)} for f in ('y','loc')}
  tar=targets(r);vis=[];j=card['newq']
  for s,t in ((card['first'],r['common19']),(j,r['O421'][0])):
   g=tar[s];vis.append(dict(side=s,receipt=rec(t,g)+entry(t,g,'event')[:8]))
  from actor418 import sym
  qobs=int(sym(np.array(vis[1]['receipt'])));expected=dict(action=log['dec'][u][0]['new'],w=card['g'],wpost=card['gpost'][j][qobs],predicted=card['post'][j][qobs]);cases.append(dict(id=f'{i}/{k}/{w}/{u}',trace=trace,root=root,visible=vis,expected=expected))
 cfg=read(o/'start.json');fit=P/('wire_fit' if cfg['wire'] else 'fit1');r=read(fit/'exit.json');path=P/('component_wire.zip' if cfg['wire'] else 'feedback421.zip');p0=V20/'feedback420.zip';assert sha(p0)==read(V20/'exam1'/'portable.json')['sha']
 with zipfile.ZipFile(path,'x',compression=zipfile.ZIP_DEFLATED) as f:
  with zipfile.ZipFile(p0) as old:
   for name in old.namelist():
    if name not in ('replay420.py','cases.json','README.txt'):f.writestr(name,old.read(name))
   kap=json.loads(old.read('cases.json'))['kappa']
  for n in ('actor421.py','replay421.py'):f.write(P/n,n)
  for i,m in enumerate(r['runs']):f.write(fit/m['best']['file'],f'gate{i}.npz')
  f.writestr('cases.json',encode_json(dict(kappa=kap,cases=cases)));f.writestr('README.txt','Requires Python and NumPy. Run python -B replay421.py. Replays pre-action hypotheses, selected test and update from the actually observed receipt; no alternative-arm observation or future evaluation is passed to the actor. Not a new environmental rollout.')
 with tempfile.TemporaryDirectory() as td:
  with zipfile.ZipFile(path) as f:f.extractall(td)
  test=subprocess.run([sys.executable,'-B',str(Path(td)/'replay421.py')],cwd=td,capture_output=True,text=True);assert not test.returncode,test.stderr
 dump(o/'portable.json',dict(complete=True,sha=sha(path),bytes=path.stat().st_size,examples=list(examples.values()),replay=json.loads(test.stdout)));print(len(cases),path.stat().st_size)
if __name__=='__main__':main(P/sys.argv[1])
