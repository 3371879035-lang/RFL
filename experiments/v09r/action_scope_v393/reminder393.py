"""Counterfactual inquiry choice at saved exact learner states; read-only. Not a no-memory training arm."""
from ground393 import *
from scopes393 import Program,Student
import argparse
from types import SimpleNamespace
def plus(c,**q):c.update({k:int(v) for k,v in q.items()})
def one(arg):
 r,c,last,i=arg;D=r/str(i);res=defaultdict(Counter);examples={};seen=set()
 points=[('initial',0)]+[('time_'+s,d['waves']) for s,d in last['marks'].items()]+[('frozen',last['waves'])]
 for tag,w in points:
  old=js(D/(tag+'.json'));first=max([v+1 for v in range(w) if v%8 in (4,5)] or [0]);end=next(v for v in range(w,w+9) if v%8 in (4,5))
  for j in range(first,min(end+1,last['waves'])):
   if j in seen or j%8>=5:continue
   seen.add(j);p=D/f'{j:03}_practice';z=arr(p/'before_prefix.npz');s=arr(p/'current_path.npz');b=arr(p/'before_terminals.npz');issued=js(p/'questions.json');paid=js(p/'purchased.json');rns=js(p/'result.json')['cost']
   for k in K:
    t=k+'_';nm=k+'/inquire';g=z[t+'g'];nn=len(g);pp=z[t+'draw'];ii=np.arange(nn);h0=np.flatnonzero(s[t+'reach'][ii,pp]);p0=pp[h0];x=s[t+'xx'][h0,p0];base=s[t+'base'][h0,p0];menu=s[t+'menu'][h0,p0];mod=Program(old[nm]['cur']);fc=mod.predict(x,base,menu);tt=t+'inquire_current_'
    assert np.array_equal(fc['means'],b[tt+'means'][h0,p0]) and np.array_equal(fc['leaf'],b[tt+'leaves'][h0,p0]) and np.array_equal(fc['pred'],b[tt+'pred'][h0,p0])
    seed=c['lottery']+j*127+i*3017+int(k=='T')*383;no=Student.ask(SimpleNamespace(service=[],T=mod.T),x,base,menu,fc,seed,'inquire');yes=issued[nm]['plans'];npaid=len(paid[nm]['rows'])
    for q in no:q['h']=int(h0[q['h']])
    for q in yes:
     h=int(np.flatnonzero(h0==q['h'])[0]);a=q['act'];hg=fc['gain'][h,a].max();v=fc['means'][h,a];rnk=(abs(v[0]-v[1])*(1+int(v[0]*v[1]<0))+hg)*(1+q['recall']);assert q['impact']==hg and np.isclose(rnk,q['rank'],rtol=1e-12,atol=1e-12)
    key=lambda a:(a['h'],a['act']);yn=list(map(key,yes));nnn=list(map(key,no));assert len(yn)==len(nnn);st=res[k];plus(st,waves=1,issued=len(yes),paid=npaid,top_changed=(yn[0]!=nnn[0]) if npaid else 0,paid_position_changed=sum(a!=b for a,b in zip(yn[:npaid],nnn[:npaid])),distinct_at_paid_cut=len(set(yn[:npaid])-set(nnn[:npaid])),had_relevant_failure=sum(q['remembered']!=-1 for q in yes[:npaid]),positive_adjustment=sum(q['recall']>0 for q in yes[:npaid]))
    pool={}
    for arm in METH:
     for rr in paid[k+'/'+arm]['rows']:
      h=rr['h'];pr=pp[h];bb=s[t+'base'][h,pr];bits=np.array(rr['bt'][pr]);yy=yscore(rr['B'],bits,rr['g']);oldv=yy[bb]
      for a in np.flatnonzero((~s[t+'menu'][h,pr])&(bits>=0)):pool[h,int(a)]=int(yy[a]-oldv)
    for pos,(a,b0) in enumerate(zip(yn[:npaid],nnn[:npaid])):
     if a==b0:continue
     if a in pool and b0 in pool:
      aa,bb=pool[a],pool[b0];plus(st,changed_both_physically_known=1,reminder_bought_help=aa>0,no_reminder_would_buy_help=bb>0,reminder_bought_harm=aa<0,no_reminder_would_buy_harm=bb<0)
      if k not in examples and yes[pos]['remembered']!=-1:examples[k]=dict(source=i,wave=j,position=pos,old_failure= yes[pos]['remembered'],with_memory=[int(z[t+'ids'][a[0]]),a[1],aa],without=[int(z[t+'ids'][b0[0]]),b0[1],bb],fact='real observed paired signed effects for these two queries, not a trial of omitting memory for the entire period')
     else:plus(st,changed_unmeasured_one_side=1)
 return dict(source=i,results=res,examples=examples,exact_waves=sorted(seen))
def main():
 from concurrent.futures import ProcessPoolExecutor
 ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');w=ap.parse_args().wire;r=H/('wire1' if w else 'run1');c=js(r/'start.json')['cfg'];last=js(r/'train_end.json');d=r/'recall_effect';d.mkdir();tot=defaultdict(Counter);ex={}
 with ProcessPoolExecutor(max_workers=min(len(c['sources']),4)) as pool:
  for q in pool.map(one,[(r,c,last,i) for i in c['sources']]):
   put(d/(str(q['source'])+'.json'),q)
   for k,v in q['results'].items():tot[k].update(v)
   for k,v in q['examples'].items():ex.setdefault(k,v)
 put(d/'summary.json',dict(results=tot,examples=ex))
if __name__=='__main__':main()
