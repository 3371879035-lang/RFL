"""Calibrate retention of a previously experienced edit by current recipient's OWN whole comparison."""
from pathlib import Path
import sys,json,pickle,numpy as np
from reuse404 import pub,proj
P=Path(__file__).resolve().parent
def readj(p):return json.loads(p.read_bytes())
def load(p):
 with p.open('rb') as f:return pickle.load(f)
def donors(training,main,S):
 info=readj(training/'banks.json');out={}
 for i in S:
  for k in 'UT':
   d={}
   for w in range(info[str(i)]['waves']):
    for z in readj(main/str(i)/(f'{w:03}_practice')/(k+'_cases.json'))['samples']:
     if 'q' in z and z['nom']['active'] in (2,3):
      p=z['nom']['active'];d[z['root']]=(z['t'],z['dim'],z['sg'] if p==2 else 4-z['sg'])
   out[i,k]=d
 return out
def utility(r,y,g):return -1 if r&~y else int(bool((y&~r)&g))
def measured(seq,ref,g,z,rule):
 b,p,e=seq;y=[utility(ref,v['bit'],g) for v in seq];t,dim,want=rule
 def sens(v):return v['tr'][t][0][dim] if len(v['tr'])>t else None
 a1,a0=sens(e),sens(p);sg=0 if a0 is None or a1 is None else 2+int(a1>a0)-int(a1<a0);dire=sg if sg in (0,2) else (3 if sg==want else 1);touch=z['t']<len(p['sub']) and p['sub'][z['t']]==z['a']
 return [y[1]-y[0],y[2]-y[0],dire,int(touch),int(e['tr']!=p['tr'])]
def xx(x,e,same,v,kind):
 vals=np.asarray(e['e']);r=np.r_[1.,same,e['near'],e['t']/14,e['t']==4,np.tanh(pub(x)@proj),vals]
 if kind==0:return r,np.zeros(2)
 a,b,l,fr,ch=v;d=np.array([a,b],float);v1=np.r_[r,d,np.eye(5)[int(a)+2],np.eye(5)[int(b)+2],d*same]
 if kind==1:return v1,d
 return np.r_[v1,np.eye(4)[int(l)],fr,ch,np.eye(4)[int(l)]*b,np.eye(4)[int(l)]*vals[0]],d
class Decision:
 def __init__(self,rr):
  self.W=[]
  for x,y in rr:self.W.append(np.linalg.solve(x.T@x+4*np.eye(x.shape[1]),x.T@y))
 def decide(self,x,e,same,v):
  out={};means={}
  for kind,n in enumerate(('past','terminal','current')):
   a,b=xx(x,e,same,v,kind);m=b+a@self.W[kind];m[0]=0. if same else m[0];means[n]=m.tolist();out[n]=int(np.argmax(np.r_[0.,m]))
  out['follow']=int(np.argmax([0.,*v[:2]]));out['raw']=2;out['base']=0;out['parent']=1;return out,means
def fit(pr,tr,ft,main,out):
 from export404 import read
 S=readj(pr/'start.json')['sources'];hist=donors(pr,main,S);model=load(ft/'model.pkl');D=[([],[]) for _ in range(3)];nn=0
 for i in S:
  for p in sorted((tr/str(i)).glob('*_trial')):
   for k in 'UT':
    raw,ref,ctx,X=read(p,k)
    for r in readj(p/(k+'_cases.json')):
     hh=r['h'];es=[dict(v,e=np.asarray(v['e'])) for v in r['edits']];pp=model.public_choose(X[hh],r['g'],r['menu'],es,r['draw']);aa=pp['rich'];b=pp['base']
     if aa<7:continue
     z=es[aa-7];pa=z['p'];same=r['menu'][b]==r['menu'][pa];allm=[]
     for q in r['outcomes']:allm.append(measured([raw[q['ids'][n]] for n in (b,pa,aa)],ref[q['ref']],r['g'],z,hist[i,k][z['donor']]))
     for m,actual in enumerate(allm):
      truth=np.mean([v[:2] for j,v in enumerate(allm) if j!=m],0)
      for kind,(ds,ys) in enumerate(D):
       inp,anchor=xx(X[hh],z,same,actual,kind);ds.append(inp/np.sqrt(3));ys.append((truth-anchor)/np.sqrt(3))
     nn+=1
 ob=Decision([(np.array(a),np.array(b)) for a,b in D])
 with (out/'decision.pkl').open('xb') as f:pickle.dump(ob,f,protocol=5)
 with (out/'hypotheses.pkl').open('xb') as f:pickle.dump(hist,f,protocol=5)
 (out/'fit.json').write_text(json.dumps(dict(independent_recipient_training_roots=nn,rows=nn*3)),encoding='utf8')
if __name__=='__main__':
 from recipient404 import fit
 pr,tr,ft,main,out=[P/s for s in sys.argv[1:6]];out.mkdir();fit(pr,tr,ft,main,out)
