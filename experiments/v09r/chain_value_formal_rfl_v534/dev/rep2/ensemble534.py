"""Pure equal-weight inference on a common live history. No trained combiner."""
import core534 as C
from plant534 import *
import functools
ROOT=D
REPS=('rep1','rep2','rep3')
native_head=C.head
native_branch=C.branch
def logit(x):
 a=np.clip(x,1e-14,1-1e-14)
 return np.log(a)-np.log1p(-a)
def average(array):
 a=np.array(array,dtype=float)
 b=logit(C.prob(a).mean(0))
 b[:,9:11]=a[:,:,9:11].mean(0)
 return b
@functools.lru_cache(None)
def weights(name):
 models=[]
 for rep in REPS:
  with np.load(ROOT/rep/(name+'.npz')) as src:models.append(dict(src))
 return dict(members=models,temp=1.)
def predict(w,m,x,summary=False):
 return average([native_head(a,m,x,summary) for a in w['members']])
def proc(w,m,x,summary_view=False,cache=False):
 if 'members' not in w:return native_branch(w,m,x,summary_view,cache)
 outs,gs=zip(*(native_branch(a,m,x,summary_view,cache) for a in w['members']))
 out=average(outs)
 out[:,2]=logit(np.mean([C.prob(t[:,2],a['temp']) for a,t in zip(w['members'],outs)],0,dtype=float))
 return out,logit(C.prob(np.array(gs,float)).mean(0))
ensemble=Path.cwd().resolve()==D
if ensemble:
 C.load=weights;C.head=predict;C.branch=proc
import panelA,panelT,end534,panelB
original_att=panelA.att
def ev(m,x,w,summary=False):
 vals=[]
 for a in w['members']:
  u=native_head(a,m,x,summary)
  v=C.prob(u[:,:9]);v[:,2]=C.prob(u[:,2],a['temp']);vals.append(v)
 return np.mean(vals,0,dtype=float)
def att(w,m,x):
 scores=np.array([original_att(a,m,x) for a in w['members']],float)
 p=np.exp(scores-scores.max(-1,keepdims=True))
 return np.log(np.maximum(1.e-50,(p/p.sum(-1,keepdims=True)).mean(0)))
orig=panelT.proposals
def capture(r):
 h=orig(r);t=h['terminal']
 if 'proc' in t:
  s=C.State(0,[],'r');s.observe((),h['o'],False);s.observe(h['a'],h['receipt'],False)
  m=C.history(s.M,0);x=s.query(t['menu'],s.left)
  t['parts']=[(native_branch(a,m,x[:,:C.X])[0],native_head(a,m,x,True),native_head(a,m,x)) for a in weights('r')['members']]
 return h
if ensemble:
 panelA.att=att;panelA.evalview=ev;panelT.proposals=capture
if __name__=='__main__':
 cmd=sys.argv[1];print(time.strftime("%H:%M:%S"),Path.cwd().name,cmd,flush=True)
 if cmd=='post':
  assert ensemble
  from post534 import actual,train
  from onpolicy534 import collect
  import shutil
  rows=collect('post');y=jobs(actual,rows);dump('post.grade',y)
  from rankfit import fit_rank
  fit_rank(rows,y);train(rows,y);train(rows,y,'typed_',True)
  train(rows,y,'plain_');train(rows,y,'plain_typed_',True)
  seal('post.finish',['plain_post.npz','plain_oof.pkl','plain_typed_post.npz','plain_typed_oof.pkl','rank.npz','post.open','post.grade','oof.pkl','post.npz','typed_oof.pkl','typed_post.npz'])
  del rows,y
  from select534 import compare
  compare()
 elif cmd in ('Vplan','Tplan'):
  tag=cmd[0];check(ROOT/('lock'+tag+'.json')) if ensemble else check('final.lock')
  roots=read(ROOT/'design.json')['hold'] if tag=='V' else read('roots.json')
  for name,func,key in [('cover',panelT.cover,'cover_test'),('plan',panelT.flow,'value_test'),('transfer',panelA.plan,'transferT')]:
   dump(tag+'.'+name,jobs(func,roots[key]))
 elif cmd in ('Vscore','Tscore'):
  tag=cmd[0];assert read(ROOT/(tag+'.open'))['seal']==sha(ROOT/(tag+'.seal'))
  data=raw(tag+'.cover');dump(tag+'.endgrade',jobs(end534.score,data))
  dump(tag+'.cgrade',jobs(panelT.scorecover,data))
  dump(tag+'.grade',jobs(panelA.grade,raw(tag+'.transfer')))
 elif cmd in ['A','B']:
  p=panelA if cmd=='A' else panelB
  check('lock'+cmd+'.json')
  data=jobs(p.plan if cmd=='A' else p.batch,read('roots.json')[cmd])
  dump(cmd+'.plan',data);seal(cmd+'.seal',['lock'+cmd+'.json',cmd+'.plan'])
  put(cmd+'.open',dict(time=time.time(),seal=sha(cmd+'.seal')))
  dump(cmd+'.grade',jobs(p.grade if cmd=='A' else p.score,data))
  seal(cmd+'.finish',[cmd+'.open',cmd+'.grade'])
