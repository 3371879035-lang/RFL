from audit_b import *
import subprocess,zipfile,tempfile
def go(wire):
 o=B/('wire' if wire else 'exam1');s=read(o/'audit.json');ex=[]
 for w in s['workers']:
  with gzip.open(o/'stored'/f"{w['i']}.json.gz",'rt',encoding='utf8') as f:ex+=json.load(f)
 rr=next((x for x in ex if x['locks']['hidden']!=x['locks']['read']),ex[0]);i,k,w,h=rr['i'],rr['k'],rr['w'],rr['h'];d=o/'capture'/str(i)/f'{w:03d}_blind';R,_,_,_=stored(d);r=next(z for z in read(d/(k+'_rows.json')) if z['h']==h);tr=R[k,r['first'][0]][0][9];public={z:r[z] for z in ('g','opts','base','q','a','b')};public['f']={z:r['f'][z] for z in ('pre','other')}
 for st,j in zip(('one','two','three'),(r['q'],r['a'],r['b'])):public[st]={field:{str(j):entry(r[st],j,field)} for field in ('y','loc')}
 p=r['probe_b']['probe'];j=r['nom'];tg=targets(r)[j];v=lambda z,j:dict(y=rec(z,j),event=entry(z,j,'event'))
 evidence=dict(ordinary_trace=tr,public_record=public,issued=[p,r['probe_b']['channel']],diagnostic=v(r['d'],p),nominated=j,confirmation=v(r['cf'],tg),committed=r['locks'])
 name=B/('wire_portable.zip' if wire else 'feedback417b.zip')
 with zipfile.ZipFile(name,'x',compression=zipfile.ZIP_DEFLATED) as z:
  for n in ('reader417b.py','replay_b.py'):z.write(B/n,n)
  for n in ('actor417.py','planner417.py','adapter417.py'):z.write(D/n,n)
  z.write(OLD.parent/'whole_hypotheses_v414'/'features414.py','features414.py');z.write(weights(False),'probe.npz');z.write(B/'fit1'/'head.npz','head.npz');z.writestr('evidence.json',encode_json(evidence));z.writestr('README.txt','Python and NumPy only: python replay_b.py\nReplays a saved, already physically executed case; not new practice. The trial is always performed before the full reader can select its final action. A diagnostic tool, not a general causal model.')
 with tempfile.TemporaryDirectory() as td:
  with zipfile.ZipFile(name) as z:z.extractall(td)
  s=subprocess.run([sys.executable,'-B',str(Path(td)/'replay_b.py')],cwd=td,capture_output=True,text=True,check=True)
 dump(o/'portable.json',dict(sha=sha(name),source=[i,k,w,h],output=s.stdout));print(s.stdout)
if __name__=='__main__':go(len(sys.argv)>1 and sys.argv[1]=='wire')

