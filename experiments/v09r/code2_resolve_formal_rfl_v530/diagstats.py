from stats528 import *
def analyze():
 check('diag.lock');check('diag.seal');check('diag.finish')
 assert read('diag.open')['seal']==sha('diag.seal')
 rows=raw('diag.plan');Y=raw('diag.grade');old=read('../axis_scope_formal_rfl_v529/axes.json')
 assert sha('../axis_scope_formal_rfl_v529/axes.json')==read('before529.json')['axes.json']
 def calc(sub):
  terms={};num={};errors=[];probs=[]
  def add(k,v):num[k]=num.get(k,0)+int(v)
  for d,y in sub:
   n=len(d['Q']);i=d['pick'];p=d['p'];v=d['v'].copy();v[0]=0
   assert y.shape==(n+len(d['more']),32)
   t,b,c=p.T;valid=c>=c[0];raw=v.argmax()
   assert np.where(valid,v,-np.inf).argmax()==i
   z=(y==3);first=z[:,:16].mean(1);oracle=first[:n].argmax()
   add('frozen',i==0);add('excluded',(~valid).sum());add('chose_different_without_cut',i!=raw);add('any_accel',any(d['accelerate']));add('any_3',any(a[-1]==3 for q in d['Q'] for a in q))
   add('incumbent',i==0);add('opps',d['n']);add('has_extra',len(y)>n)
   add('any_dominant_cut',np.any(~valid&(t>t[0])&(b>=b[0])))
   add('heldout_oracle_cut',not valid[oracle]);add('oracle_extra',first.argmax()>=n)
   add('q',n)
   proposals=dict(current=0,selected=i,uncut=raw,p3=c.argmax(),pTime=t.argmax(),prod=(t*b).argmax(),pareto=np.where((b>=b[0])&valid,t,-np.inf).argmax(),oracleQ=oracle,oracleExtended=first.argmax(),oracleValid=np.where(valid,first[:n],-np.inf).argmax(),oracleMax=z[:n].mean(1).argmax())
   for k,j in proposals.items():
    a=y[j,16:] if k.startswith('oracle') and k!='oracleMax' else y[j]
    terms.setdefault(k,[]).append(np.bincount(a,minlength=4)/len(a))
   terms.setdefault('all',[]).append(np.bincount(y[:n].flatten(),minlength=4)/(32*n))
   terms.setdefault('selected2nd',[]).append(np.bincount(y[i,16:],minlength=4)/16)
   probs.append(np.array([p[0],p[i],p[c.argmax()]]))
   target=np.stack([y[:n]&1,y[:n]>>1,z[:n]],axis=2).mean(1)
   errors.append(np.array([p[0]-target[0],p[i]-target[i],p[c.argmax()]-target[c.argmax()]]))
  return dict(n=len(sub),counts=num,dist={k:np.mean(w,axis=0) for k,w in terms.items()},bias=np.mean(errors,axis=0),pred=np.mean(probs,axis=0))
 data=list(zip(rows,Y,strict=True))
 out={k:calc([(a,b) for a,b in data if test(a)]) for k,test in [('all',lambda a:True),('repeat',lambda a:a['repeat']),('seen',lambda a:a['seen']),('empty',lambda a:a['length']==0),('single',lambda a:a['length']==1),('double',lambda a:a['length']==2)]}
 out['legacy']=old['axis']['matrix'][2]
 return out
if __name__=='__main__':
 out=analyze();save('diag.json',out)
 for k,v in list(out.items())[:-1]:
  print(k,v['n'],v['counts'])
  print({a:round(100*b[3],2) for a,b in v['dist'].items()});print('bias',v['bias'].round(4))
