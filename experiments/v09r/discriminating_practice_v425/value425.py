from fit425 import *
def local_law(rd,c,which,e,j,k4,k5):
 # Only invoked for an uncertified target reader. No Y, no same-draw pairing.
 a=c['arms'][which];dist=np.maximum(0,rd.norm-2*(rd.emb@e)+e@e);n=np.argpartition(dist,159)[:160];v=np.exp(-dist[n]/max(1e-5,dist[n].max()));x=rd.mid[n,j]==k4;z=rd.mid[n,c['q']]==k5;pr=(x.sum(1)*z.sum(1)-(x&z).sum(1))/12;v=v*(4*pr+2*(np.average(pr,weights=v)*160+1)/176)/6
 enc=rd.code[n,a['r']];cells=16*enc[:,a['arm'],I].astype(int)+enc[:,c['q'],J];w=np.broadcast_to((v/12)[:,None],cells.shape);p=np.bincount(cells.ravel(),weights=w.ravel(),minlength=256).reshape(16,16)+.25/256;return p/p.sum()
def choose(rd,c,e,j,k4,k5,kap,weights):
 x,z=np.mgrid[:16,:16];values=[];mov=[]
 for i,arm in enumerate(c['arms']):
  u=heads(c,i,x,z,kap)@weights;b=heads(c,i,x,z,kap,read6=False)@weights;gain=np.maximum(u,0)-(b>0)*u
  if np.any(gain!=0):
   p=arm['tab']['P'] if arm['ok'] else local_law(rd,c,i,e,j,k4,k5);values.append(float((gain*p).sum()));mov.append(float(((u>0)!=(b>0)).__mul__(p).sum()))
  else:values.append(0.);mov.append(0.)
 return int(values[1]>values[0]),values,mov
def held_source(arg):
 i,o=arg;src=P25/'practice1';z,X=loadpart(src,P25/'trace1',i);rd=Reader();M=oldactor(False);C=learned(False);R=loader(False);W=weights421(False);eq=loadall();B=eq[0];mi=read(P25/'fit1'/'model.json');kap=mi['kappa'];weights=np.array(mi['weights']);idx=np.flatnonzero(z['fund']&(z['inc']==0)&(z['window']%5==4));E=embed(B,z['root'],z['px'],z['stats'],z['first'],z['receipt'],z['inc']);rows=[]
 for lo in range(0,len(idx),40):
  ix=idx[lo:lo+40];ps=parents(M,C,R,W,B,*[z[n][ix] for n in ('root','px','stats','inc','first','receipt')])
  for u,p in zip(ix,ps):
   j=p['J'];k4=int(z['O'][u,0,j]);v=initial424(eq,p,k4,X[u,0,j],0);q=v['q'];g=p['s'] if not q else 1-p['s'];k5=int(z['O'][u,1,g]);b=disposition(v,k5,X[u,1,g],B)
   if not (b['primary'] or b['agree']):continue
   c=rd.prepare(E[u],p['j'],k4,q,k5,b['m']);a,uv,mov=choose(rd,c,E[u],p['j'],k4,k5,kap,weights);rows.append([i,int(z['id'][u]),b['primary'],c['ask'],a,uv,mov])
 return rows
def run():
 o=P25/'decision_value';o.mkdir();f=P25/'fit1'/'model.json';m=read(f);assert m['weights']==[1.,0.,0.]
 dump(o/'pre.json',dict(protocol=sha(P25/'DECISION_VALUE.md'),code=sha(P25/'value425.py'),fit=sha(f),original_blind_unchanged=True,source_of_revision='C fitted weights and diagnostic C holdout only; no D outcomes read'))
 with ProcessPoolExecutor(2) as ex:rows=[r for part in ex.map(held_source,[(i,o) for i in range(8)]) for r in part]
 assert all(r[4]==0 and r[5][1]==0 for r in rows)
 out={k:dict(n=len(s),original_other=sum(r[3] for r in s),revised_other=sum(r[4] for r in s),strict_target_preference=sum(r[5][0]>0 for r in s),both_zero=sum(r[5][0]==0 for r in s)) for k,s in [('all',rows),('primary',[r for r in rows if r[2]])]}
 assert out['all']['n']==m['evaluation']['check']['rows'] and out['all']['original_other']==m['evaluation']['check']['other'];dump(o/'check.json',dict(complete=True,pre=sha(o/'pre.json'),checks=out,reads_no_D=True));print(out,flush=True)
if __name__=='__main__':run()
