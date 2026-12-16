from exam417 import *
from audit416 import frames
from adapter417 import make_public
from planner417 import query
import tempfile,zipfile,subprocess
def go(wire):
 out=D/('wire_exam' if wire else 'exam1');assert read(out/'audit.json')['complete'];ww=weights(wire);model=ProbeNet(ww)
 pool=[]
 for w in read(out/'audit.json')['workers']:
  p=out/'stored'/f"{w['i']}.json.gz"
  with gzip.open(p,'rt',encoding='utf8') as f:
   for r in json.load(f):
    tt=r['trace'].get('local',{})
    if 'nominated' in tt:pool.append((r,tt))
 assert pool
 rr,tt=next(((a,b) for a,b in pool if b['nominated']!=b['prior_nom']),pool[0]);i,k,w,u=rr['i'],rr['k'],rr['w'],rr['u'];folder=out/'capture'/str(i)/f'window_{w}_{k}';R,M,ad,ph=frames(folder,k);data=read(folder/'records.json');r=data['rows'][u];tr=R[int(u.split(':')[0])][k,r['first'][0]][0][9];raw={key:r[key] for key in ('g','opts','base','q','a','b')};raw['f']={j:r['f'][j] for j in ('pre','other')}
 for key,j in zip(('one','two','three'),(r['q'],r['a'],r['b'])):raw[key]={n:{str(j):entry(r[key],j,n)} for n in ('y','loc')}
 cd=make_public(tr,raw);cx,x=encode(tr,r['g'],r['opts'],programs(r['opts']));root,px,cc=pack(r,cx,x,programs(r['opts']));np.testing.assert_array_equal(cd['root'],root);np.testing.assert_array_equal(cd['px'],px);np.testing.assert_array_equal(cd['stats'],cc)
 q=query(*model.distributions(root,px),cd['menu']);assert (q['probe'],q['channel'],q['pre'])==(tt['probe'],tt['channel'],tt['prior_nom']);side=tt['nominated'];jj=cd['targets'][side]
 def vis(t,p):
  z=data['tours'][u][f'{t}:{p}'];return dict(y=rec(z,p),event=entry(z,p,'event'))
 example=dict(trace=tr,before=raw,issued=[tt['probe'],tt['channel'],tt['prior_nom']],diagnostic=vis(3,tt['probe']),nominated=side,ordinary_confirmation=vis(4,jj),locked=rr['locks']['local'])
 dest=D/('wire_component.zip' if wire else 'feedback417.zip')
 with zipfile.ZipFile(dest,'x',compression=zipfile.ZIP_DEFLATED) as z:
  for n in ('USE.md','actor417.py','planner417.py','adapter417.py','example417.py'):z.write(D/n,n)
  z.write(OLD.parent/'whole_hypotheses_v414'/'features414.py','features414.py');z.write(ww,'probe.npz');z.writestr('example.json',encode_json(example))
 with tempfile.TemporaryDirectory() as td:
  with zipfile.ZipFile(dest) as z:z.extractall(td)
  p=subprocess.run([sys.executable,'-B',str(Path(td)/'example417.py')],cwd=td,capture_output=True,text=True,check=True)
 dump(out/'portable.json',dict(complete=True,path=dest.name,sha=sha(dest),source=[i,k,w,u],checkpoint=sha(ww),replay=p.stdout));print(p.stdout)
if __name__=='__main__':go(len(sys.argv)>1 and sys.argv[1]=='wire')

