from source423 import *
from audit416 import frames
from report423 import allrows
import zipfile,tempfile,subprocess
def main(o):
 rr=allrows(o);z=read(o/'result.json')['result'];chosen={}
 for name,d in z['open'].get('examples',{}).items():chosen.setdefault(tuple(d[k] for k in ('i','k','w','u')),name)
 if not chosen and rr:chosen[tuple(rr[0][k] for k in ('i','k','w','u'))]='wire'
 B=Bank(P22/'bank'/'memory.npz');out=[]
 for (i,k,w,u),name in chosen.items():
  fo=o/'capture'/str(i)/f'window_{w}_{k}';R=frames(fo,k)[0][int(u.split(':')[0])];d=read(fo/'records.json');r=d['rows'][u];c=d['cards'][u];s=c['first'];J=c['J'];q=c['q'];ta=targets(r);a=ta[s if q==0 else 1-s];base={n:r[n] for n in ('g','q','a','b','opts','base')};base['f']={n:r['f'][n] for n in ('pre','other')}
  for key,v in zip(('one','two','three'),('q','a','b')):
   j=r[v];base[key]={h:{str(j):entry(r[key],j,h)} for h in ('y','loc')}
  t0=r['common19'];t1=r['incident423'];t2=r['verify423'][0];x=process(t2,a);sv=int(D[token(t2,a)]);b=int(apply(features(x,B.features,B.cuts),c['rule'][q]));vis=[dict(side=s,receipt=rec(t0,ta[s])+entry(t0,ta[s],'event')[:8]),dict(side=J,receipt=rec(t1,ta[J])+entry(t1,ta[J],'event')[:8],x=process(t1,ta[J]).tolist()),dict(relative=q,signed=sv-2,x=x.tolist())];out.append(dict(name=name,trace=R[k,r['first'][0]][0][9],root=base,visible=vis,expect=dict(rules=c['rule'],action=d['actions'][u][0]['new'],bit=b,ph=c['posterior'][q][b][sv])))
 wire=read(o/'start.json')['wire'];fit=P23/('wire_fit' if wire else 'fit1');info=read(fit/'exit.json');fn=P23/('wire_model.zip' if wire else 'feedback423.zip');old=P22/'feedback422.zip';assert sha(old)==read(P22/'exam1'/'portable.json')['sha']
 with zipfile.ZipFile(fn,'x',compression=zipfile.ZIP_DEFLATED) as ar:
  with zipfile.ZipFile(old) as src:
   for k in src.namelist():
    if k not in ('cases.json','README.txt','replay422.py'):ar.writestr(k,src.read(k))
   kappa=json.loads(src.read('cases.json'))['kappa']
  for k in ('actor423.py','policy423.py','replay423.py'):ar.write(P23/k,k)
  ar.write(P23/'bank'/'halves.npz','halves.npz')
  for k,v in info['models'].items():ar.write(fit/v['best']['file'],'m423_'+k+'.npz')
  ar.writestr('cases.json',encode_json(dict(kappa=kappa,cases=out)));ar.writestr('README.txt','Extract and run python -B replay423.py (Python and NumPy). Three actual public receipts; no future utility or unasked branch at inference. The rank hypotheses are predictions, not causal truth. This is a replay, not a new training or simulator run.')
 with tempfile.TemporaryDirectory() as tmp:
  with zipfile.ZipFile(fn) as ar:ar.extractall(tmp)
  done=subprocess.run([sys.executable,'-B',str(Path(tmp)/'replay423.py')],cwd=tmp,capture_output=True,text=True);assert done.returncode==0,done.stderr
 dump(o/'portable.json',dict(complete=True,bytes=fn.stat().st_size,sha=sha(fn),replay=json.loads(done.stdout)));print(fn.name,len(out),sha(fn))
if __name__=='__main__':main(P23/sys.argv[1])
