"""Post-hoc diagnostic; not a real capable policy. What if exactly one forecast, at a time, had been right? Correct only an already measured quantity, scoring the SAME historically committed response to the later receipt."""
from fork_model396v2 import *
from concurrent.futures import ProcessPoolExecutor
def one(i):
 r=HERE/'fork2';d0=r/str(i);cfg=js(r/'start.json')['cfg'];th={k:Think(i,k,cfg) for k in K};tot=defaultdict(Counter);by=defaultdict(Counter);ex={}
 def inc1(group,key,**kv):group[key].update(kv)
 for jj in range(cfg['blind_panels']):
  d=d0/f'{jj:03}_blind';Z=arr(d/'public_before.npz');ini=js(d/'issued_early.json')['plans'];lt=js(d/'late_before_service.json');S=js(d/'service.json');real=js(d/'real_programs.json')
  for k in K:
   z=pubz(Z,k);rr=real[k];R=ini[k];u0=np.array(R['early']['natural']);hidx=np.arange(len(u0));H=th[k].forecast(z,u0);phi0=phi(z,H);raw=lt[k]['prefix'];records=[];where=[]
   for p in raw:
    if p['o5'] is not None:
     h=p['h'];u=p['u'];records.append((data4(z['x'][h],u),observed(p['o4'],p['o5'],p['exec4']),int(z['g'][h]),p['nat']));where.append((h,u))
   st=th[k].actual(records);loc={q:j for j,q in enumerate(where)};cells={ (p['h'],p['u']):p for p in raw}
   for role in ['directed','ordinary']:
    key=k+'/'+role;nm=role+'/full';early=np.array(R['early'][nm]);fit=R['fit'][role];w=np.array(fit['w']);hn=H['base']+phi0@np.array(fit['co']);he=(np.einsum('nucam,am->nuca',H['r'],w,optimize=True).max(3)*H['p']).sum(2);rn=np.zeros_like(hn);re=np.zeros_like(he);mask=np.zeros_like(hn,dtype=bool);la={}
    for (h,u),ob in cells.items():
     idx=loc.get((h,u));a0=ob['nat']
     if idx is None:a=-3
     else:
      vals=np.einsum('am,am->a',st['v'][idx],w);a=int(vals.argmax()) if vals.max()>vals[a0] else a0
     la[h,u]=a;mask[h,u]=True;b=S[k][h]['ref']['bit'];g=z['g'][h];rc=rr[h]['branches'];yn=uof(b,rc[f'{u}/{a0}']['bit'],g);ya=uof(b,rc[f'{u}/{a}']['bit'],g);rn[h,u]=yn;re[h,u]=ya-yn
    def best(x):
     a=np.where(mask,x,-np.inf).argmax(1);return np.where(x[hidx,u0]>=x[hidx,a],u0,a)
    cand=best(hn+he);assert np.array_equal(cand,early)
    modes={'modeled_both':cand,'fix_natural_only':best(rn+he),'fix_response_only':best(hn+re),'fix_both':best(rn+re),'fixed_early':u0}
    val=rn+re
    assert np.array_equal(np.array(lt[k]['asked'][nm]),[la[h,u] for h,u in enumerate(cand)]) and np.array_equal(val[hidx,cand],[t['values'][nm] for t in rr])
    for label,a in modes.items():
     delta=val[hidx,a]-val[hidx,cand];inc1(tot,key+'/'+label,n=len(a),changed=int((a!=cand).sum()),relative_full=int(delta.sum()),relative_fixed=int((val[hidx,a]-val[hidx,u0]).sum()),help=int((delta>0).sum()),harm=int((delta<0).sum()))
    for h,u in zip(hidx,cand):
     for v in np.flatnonzero(mask[h]):
      if v==u0[h]:continue
      ins=v==u;p0=float(hn[h,v]-hn[h,u0[h]]);p1=float(he[h,v]-he[h,u0[h]]);t0=int(rn[h,v]-rn[h,u0[h]]);t1=int(re[h,v]-re[h,u0[h]]);lab=key+('/chosen' if ins else '/not_chosen');inc1(by,lab,n=1,kappa_pred=p0,kappa_real=t0,response_pred=p1,response_real=t1,kappa_squared=(p0-t0)**2,response_squared=(p1-t1)**2,whole_pred=p0+p1,whole_real=t0+t1,kappa_signed_n=int(t0!=0),kappa_sign_correct=int(t0!=0 and np.sign(p0)==np.sign(t0)),response_signed_n=int(t1!=0),response_sign_correct=int(t1!=0 and np.sign(p1)==np.sign(t1)))
      if role=='directed' and ins and t0<0 and t0+t1<0 and k not in ex:ex[k]=dict(source=i,panel=jj,root=int(z['ids'][h]),old_early=int(u0[h]),new_early=int(v),respond_old=int(la[h,int(u0[h])]),respond_new=int(la[h,v]),predicted=[p0,p1],experienced=[t0,t1])
 return dict(comparison=tot,forecasts=by,examples=ex)
if __name__=='__main__':
 d=HERE/'fork2'/'localize';d.mkdir();out={n:defaultdict(Counter) for n in ['comparison','forecasts']};ex={}
 with ProcessPoolExecutor(max_workers=4) as pool:
  for i,z in enumerate(pool.map(one,range(8))):
   put(d/(str(i)+'.json'),z)
   for g,q in out.items():
    for k,v in z[g].items():q[k].update(v)
   for k,v in z['examples'].items():ex.setdefault(k,v)
 put(d/'all.json',dict(**out,examples=ex,note='All case-by-case repairs here read measured blind outcomes. None is a deployable policy or extra training.'))
