"""Descriptive trace replay only, no scoring or training calls."""
import stage538 as s
from audit538 import *
def init():
 s.configure(read('pilot/selection.json')['choice'])
 s.init(Path('dev'))
def replay(row):
 r=row['r'];c=s.W.context(r)
 m,old,log,_=s.block(c,0,s.W.incumbent(c),[],0,'r',s.models['r'])
 assert json.loads(json.dumps([old,log]))==[row['old'],row['warm']]
 v=s.play(s.W.context(r,0,1),60000,old);h=(m+[s.packet(old,v,1)])[-s.L:]
 Q,e=s.proposals(h);f=s.choose(s.models['r'],'r',h,Q,1,True)
 record=[f,s.trace(h,1),Q,e,s.forecast(h,Q)]
 assert json.loads(json.dumps(record))==row['changed']
 p=s.predict(s.models['r'][0],'r',h,Q,1)
 j=int(s.nomination(p,True)) if len(Q)>1 else 0
 assert f==Q[0] or Q[j]==f
 return dict(r=r,triplet=p[:,[8,1,2]].tolist(),nom=j,final=Q.index(f))
if __name__=='__main__':
 with s.Pool(11,initializer=init) as pool:
  rows=list(pool.map(replay,gz('dev/commit1.gz'),chunksize=3))
 assert len(rows)==512
 with open('actual_context538.json','x') as f:json.dump(rows,f)
 print('Exact decision replay',len(rows))
