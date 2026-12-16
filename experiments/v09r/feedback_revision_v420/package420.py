from report420 import *
from audit416 import frames
import zipfile,tempfile,subprocess
def main(o):
 z=read(o/'result.json');wire=z['wire'];ss=z['results']['open'];pool=readrows(o);chosen={}
 for n in ('null_better_from_read','null_worse_from_read','counter_better_from_read','counter_worse_from_read','read_better','read_worse','new_better','new_worse'):
  if n in ss.get('examples',{}):
   v=ss['examples'][n];ix=tuple(v[a] for a in ('i','k','w','u'));chosen.setdefault(ix,n)
 if not chosen:
  v=pool[0];chosen[tuple(v[a] for a in ('i','k','w','u'))]='plumbing'
 cases=[]
 for ix,why in chosen.items():
  i,k,w,u=ix;folder=o/'capture'/str(i)/f'window_{w}_{k}';dd=read(folder/'records.json');paper=dd['predictions'][u];v=dd['rows'][u];R=frames(folder,k)[0][int(u.split(':')[0])];trace=R[k,v['first'][0]][0][9];r={n:v[n] for n in ('g','q','a','b','opts','base')};r['f']={n:v['f'][n] for n in ('pre','other')}
  for n,wh in [('one','q'),('two','a'),('three','b')]:
   j=v[wh];r[n]={l:{str(j):entry(v[n],j,l)} for l in ('y','loc')}
  vis=[];tar=targets(v)
  for s,t in [(paper['first'],v['common19']),(paper['ask'],v['paid20'][0])]:
   j=tar[s];vis.append(dict(side=s,receipt=rec(t,j)+entry(t,j,'event')[:8]))
  cases.append(dict(id='/'.join(map(str,ix)),root=r,trace=trace,visible=vis,expected=dd['locks'][u][0]))
 fit=P20/('wire_fit' if wire else 'fit1');r=read(fit/'exit.json');path=P20/('wire_component.zip' if wire else 'feedback420.zip');old=V19/'feedback419.zip';assert sha(old)==read(V19/'exam1'/'portable.json')['sha']
 with zipfile.ZipFile(path,'x',compression=zipfile.ZIP_DEFLATED) as out:
  with zipfile.ZipFile(old) as src:
   for name in ('adapter417.py','features414.py','actor418.py','pair419.py','embed.npz','fold0.npz','fold1.npz','critic.npz','chooser0.npz','chooser1.npz','ridge.npz'):out.writestr(name,src.read(name))
  for name in ('actor420.py','replay420.py'):out.write(P20/name,name)
  for i,rr in enumerate(r['runs']):out.write(fit/rr['best']['path'],f'read{i}.npz')
  out.writestr('cases.json',encode_json(dict(kappa=r['conjugate']['kappa'],cases=cases)));out.writestr('README.txt','Python + NumPy: python -B replay420.py. Prior, actual paid question, actual received outcome, posterior and retention under the frozen and revised readers. No future evaluation feedback or unasked answer in these cases. This is a local component, not an independent environment rollout.')
 with tempfile.TemporaryDirectory() as td:
  with zipfile.ZipFile(path) as v:v.extractall(td)
  test=subprocess.run([sys.executable,'-B',str(Path(td)/'replay420.py')],cwd=td,capture_output=True,text=True,check=True)
 dump(o/'portable.json',dict(sha=sha(path),bytes=path.stat().st_size,examples=list(chosen.values()),replay=json.loads(test.stdout)));print('portable',len(cases),path.stat().st_size)
if __name__=='__main__':main(P20/sys.argv[1])

