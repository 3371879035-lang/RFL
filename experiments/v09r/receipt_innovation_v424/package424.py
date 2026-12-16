from card424 import *
from report424 import allrows
from audit416 import frames
import zipfile,inspect,tempfile,subprocess
def package(o):
 r=read(o/'result.json')['result']['open'];rows=allrows(o);chosen={}
 for nm,v in r.get('examples',{}).items():chosen.setdefault(tuple(v[k] for k in ('i','w','k','u')),nm)
 if not chosen:
  v=rows[0];chosen[tuple(v[k] for k in ('i','w','k','u'))]='wire_example'
 case=[];B,_=archive()
 for (i,w,k,u),nm in chosen.items():
  fo=o/'capture'/str(i)/f'window_{w}_{k}';R=frames(fo,k)[0][int(u.split(':')[0])];r=read(fo/'records.json')['rows'][u];v=next(z for z in rows if (z['i'],z['w'],z['k'],z['u'])==(i,w,k,u));t0=r['common19'];t4=r['incident424'];t5=r['verify424'];ta=targets(r);s=r['side19'];j=ta.index(int(next(iter(t4['ids'][2]))));a=ta[s if not v['q'] else 1-s];root={key:r[key] for key in ('g','q','a','b','opts','base')};root['f']={n:r['f'][n] for n in ('pre','other')}
  for key,h in zip(('one','two','three'),('q','a','b')):
   ix=r[h];root[key]={b:{str(ix):entry(r[key],ix,b)} for b in ('y','loc')}
  vis=[dict(side=s,receipt=rec(t0,ta[s])+entry(t0,ta[s],'event')[:8]),dict(side=j,receipt=rec(t4,ta[j])+entry(t4,ta[j],'event')[:8],x=process(t4,ta[j]).tolist()),dict(relative=v['q'],receipt=rec(t5,a)+entry(t5,a,'event')[:8],x=process(t5,a).tolist())];case.append(dict(name=nm,trace=R[k,r['first'][0]][0][9],root=root,visible=vis,expect=dict(rule=v['cond'],obs=v['obs'],value=v['pred']['full'],acts=v['actions'])))
 old=P23/'feedback423.zip';assert sha(old)==read(P23/'exam1'/'portable.json')['sha'];out=P24/('wire_model.zip' if o.name=='wire' else 'feedback424.zip');fit=P24/'fit2';e=read(fit/'exit.json');ms=P23/'matched_fit';mf=read(ms/'exit.json')['model']['best']['file'];hdr='import numpy as np\nimport actor424 as model\nfrom actor422 import forecast,query\nfrom actor423 import prep,engine\nfrom parent422 import D,incident\n'
 with zipfile.ZipFile(out,'x',compression=zipfile.ZIP_DEFLATED) as ar:
  with zipfile.ZipFile(old) as prev:
   kappa=json.loads(prev.read('cases.json'))['kappa']
   for n in prev.namelist():
    if n not in ('cases.json','README.txt','replay423.py','policy423.py','m423_incident.npz','m423_sign.npz'):ar.writestr(n,prev.read(n))
  ar.writestr('inference424.py',hdr+'\n'.join(inspect.getsource(fn) for fn in (prior_inputs,card,read_receipt)));ar.write(P24/'actor424.py','actor424.py');ar.write(P24/'replay424.py','replay424.py');ar.write(ms/mf,'matched.npz')
  for n,h in e['heads'].items():ar.write(fit/h['selected']['file'],f'424_{n}.npz')
  for n,h in enumerate(e['p']):ar.write(fit/h['file'],f'424_p{n}.npz')
  ar.writestr('cases.json',encode_json(dict(kappa=kappa,cases=case)));ar.writestr('README.txt','Extract this bundle, then run python -B replay424.py (Python + NumPy). Inference from three real public receipts, not from future scores. The cases illustrate both directions; they are not the full benchmark. Ranking-memory proposals are predictive, not known causes.')
 with tempfile.TemporaryDirectory() as td:
  with zipfile.ZipFile(out) as ar:ar.extractall(td)
  v=subprocess.run([sys.executable,'-B','replay424.py'],cwd=td,text=True,capture_output=True);assert v.returncode==0,v.stderr
 dump(o/'portable.json',dict(complete=True,source=sha(o/'result.json'),sha=sha(out),bytes=out.stat().st_size,replay=json.loads(v.stdout)));print(out.name,len(case),sha(out))
if __name__=='__main__':package(P24/sys.argv[1])
