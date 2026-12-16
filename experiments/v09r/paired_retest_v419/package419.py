from report419 import *
from audit416 import frames
import zipfile,tempfile,subprocess
def build(o):
 s=read(o/'start.json');wire=s['wire'];stats=read(o/'result.json')['results']['initially_open'];z=getrows(o,read(o/'audit.json'));by_id={(v['i'],v['k'],v['w'],v['u']):v for v in z};order=[];examples=stats.get('examples',{})
 for key in ('v418_better','v418_worse','book_better','book_worse','masked_better','masked_worse'):
  if key in examples:
   a=examples[key];ix=tuple(a[k] for k in ('i','k','w','u'))
   if ix not in order:order.append(ix)
 if not order:order=list(by_id)[:1]
 cases=[]
 for ix in order:
  r=by_id[ix];i,k,w,u=ix;fo=o/'capture'/str(i)/f'window_{w}_{k}';raw=read(fo/'records.json')['rows'][u];R,*_=frames(fo,k);wi=int(u.split(':')[0]);tr=R[wi][k,raw['first'][0]][0][9];p={n:raw[n] for n in ['g','opts','q','a','b','base']};p['f']={n:raw['f'][n] for n in ('pre','other')}
  for name,which in [('one','q'),('two','a'),('three','b')]:
   j=p[which];p[name]={a:{str(j):entry(raw[name],j,a)} for a in ('y','loc')}
  pick=r['picks']['pair'];s=r['first'];s2=s if not pick else 1-s;obs=[]
  for j,t in [(s,raw['common19']),(s2,raw['second19'][0])]:
   a=r['tar'][j];obs.append(dict(side=j,receipt=rec(t,a)+entry(t,a,'event')[:8]))
  cases.append(dict(id='/'.join(map(str,ix)),trace=tr,public_root=p,observed=obs,expected=dict(before_first=r['picks']['book'],after_first=pick,stop_after_first=r['stop'],masked=r['pre'][pick],final=r['actions'][0][pick],first_receipt=r['receipt'],second_receipt=r['obs'][0][pick])))
 o18=V18/'fit1';o19=P19/('wire_fit' if wire else 'fit1');z18=read(o18/'exit.json');z19=read(o19/'exit.json');package=P19/('wire_component.zip' if wire else 'feedback419.zip')
 with zipfile.ZipFile(package,'x',compression=zipfile.ZIP_DEFLATED) as f:
  for n in ('replay419.py','pair419.py'):f.write(P19/n,n)
  for path in (V18/'actor418.py',Q/'adapter417.py',Q.parent/'whole_hypotheses_v414'/'features414.py'):f.write(path,path.name)
  for path,n in [(weights417(False),'embed.npz'),(o18/'critic.npz','critic.npz'),(o19/'ridge.npz','ridge.npz')]:f.write(path,n)
  for j,g in enumerate(z18['folds']):f.write(o18/g['best']['path'],f'fold{j}.npz')
  for j,g in enumerate(z19['runs']):f.write(o19/g['best']['path'],f'chooser{j}.npz')
  f.writestr('cases.json',encode_json(cases));f.writestr('README.txt','Python and NumPy only. Run python -B replay419.py. Each case contains the initial public evidence and only the two actual visible responses used by the chosen branch; no blind future utility or unasked second response. This replays a learned chooser, not a fresh simulation or full RFL.')
 with tempfile.TemporaryDirectory() as td:
  with zipfile.ZipFile(package) as f:f.extractall(td)
  rt=subprocess.run([sys.executable,'-B',str(Path(td)/'replay419.py')],cwd=td,capture_output=True,text=True,check=True)
 dump(o/'portable.json',dict(sha=sha(package),bytes=package.stat().st_size,replays=json.loads(rt.stdout)));print('portable',len(cases),package.stat().st_size)
if __name__=='__main__':build(P19/sys.argv[1])

