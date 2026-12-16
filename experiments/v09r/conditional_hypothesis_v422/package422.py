from report422 import rows
from source422 import *
from audit416 import frames
from public422 import process
from actor422 import apply,features,Bank
from actor421 import D
import zipfile,tempfile,subprocess
def main(o):
 data=read(o/'result.json')['result'];pool=rows(o);chosen={}
 for label,d in data['open'].get('examples',{}).items():
  chosen.setdefault(tuple(d[k] for k in ('i','k','w','u')),label)
 if not chosen:
  r=pool[0];chosen[tuple(r[k] for k in ('i','k','w','u'))]='wire'
 cases=[];B=Bank(P22/'bank'/'memory.npz')
 for ix,why in chosen.items():
  i,k,w,u=ix;fo=o/'capture'/str(i)/f'window_{w}_{k}';rset=read(fo/'records.json');card=rset['cards'][u];r=rset['rows'][u];RR=frames(fo,k)[0][int(u.split(':')[0])];tr=RR[k,r['first'][0]][0][9];root={n:r[n] for n in ('g','q','a','b','opts','base')};root['f']={n:r['f'][n] for n in ('pre','other')}
  for n,j in zip(('one','two','three'),('q','a','b')):
   j=r[j];root[n]={f:{str(j):entry(r[n],j,f)} for f in ('y','loc')}
  tar=targets(r);s=card['first'];J=card['J'];q=card['q'];g=tar[s if q==0 else 1-s];v0=r['common19'];v1=r['incident422'];v2=r['verify422'][0];x=process(v2,g);val=int(D[token(v2,g)]);b=int(apply(features(x,B.features,B.cuts),card['mine']));vis=[dict(side=s,receipt=rec(v0,tar[s])+entry(v0,tar[s],'event')[:8]),dict(side=J,receipt=rec(v1,tar[J])+entry(v1,tar[J],'event')[:8],x=process(v1,tar[J]).tolist()),dict(relative=q,signed=val-2,x=x.tolist())];cases.append(dict(id='/'.join(map(str,ix)),trace=tr,root=root,visible=vis,expected=dict(rule=card['mine'],bit=b,action=rset['actions'][u][0]['new'],g=card['g'],post=card['gp'][q][b][val])))
 wire=read(o/'start.json')['wire'];fit=P22/('wire_fit' if wire else 'fit1');info=read(fit/'exit.json');fn=P22/('wire_model.zip' if wire else 'feedback422.zip');zp=V21/'feedback421.zip';assert sha(zp)==read(V21/'exam1'/'portable.json')['sha']
 with zipfile.ZipFile(fn,'x',compression=zipfile.ZIP_DEFLATED) as out:
  with zipfile.ZipFile(zp) as orig:
   for n in orig.namelist():
    if n not in ('cases.json','README.txt','replay421.py'):out.writestr(n,orig.read(n))
   kappa=json.loads(orig.read('cases.json'))['kappa']
  for f in ('actor422.py','parent422.py','public422.py','replay422.py'):out.write(P22/f,f)
  out.write(P22/'bank'/'memory.npz','memory.npz')
  for n,m in info['models'].items():out.write(fit/m['best']['file'],n+'.npz')
  out.writestr('cases.json',encode_json(dict(kappa=kappa,cases=cases)));out.writestr('README.txt','Python + NumPy: run python -B replay422.py. Propose a condition after the first test, predict before the second, then use only the second actually chosen whole experiment. No future score or unasked response is supplied during inference. This is public replay, not a new simulator run.')
 with tempfile.TemporaryDirectory() as td:
  with zipfile.ZipFile(fn) as z:z.extractall(td)
  a=subprocess.run([sys.executable,'-B',str(Path(td)/'replay422.py')],cwd=td,capture_output=True,text=True);assert a.returncode==0,a.stderr
 dump(o/'portable.json',dict(complete=True,sha=sha(fn),bytes=fn.stat().st_size,replay=json.loads(a.stdout),why=list(chosen.values())));print(len(cases),fn.stat().st_size)
if __name__=='__main__':main(P22/sys.argv[1])
