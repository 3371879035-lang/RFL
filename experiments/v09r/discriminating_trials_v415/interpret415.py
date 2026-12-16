"""Descriptive follow-up after the predeclared full-menu reversal witness was zero. No model or rollout changes."""
from shared415 import *
def one_validation(i):
 d=ROOT/'practice1'/'capture'/str(i);z=Counter();local=Counter()
 for dp in sorted(d.glob('*_practice')):
  if int(dp.name.split('_')[0]) not in (5,11):continue
  for k in 'UT':
   for r in read(dp/(k+'_cases.json')):
    if 'q' not in r:continue
    q=r['q'];uq=r['first_test']['y'][str(q)][1];ts=r['teaching'];menu=r['menu'];m=len(menu);z['roots']+=1
    d0=np.array([ts[0]['y'][str(j)] for j in menu]);d1=np.array([ts[1]['y'][str(j)] for j in menu]);ub=np.array([ts[2]['y'][str(j)][1] for j in menu]);vv=np.r_[[.5*(ts[4]['y'][str(j)][1]+ts[5]['y'][str(j)][1]) for j in menu],0.]
    flags=set()
    for a in menu:
     s0=symbol(d0[a]);s1=symbol(d1[a]);ua0=int(d0[a,1]);ua1=int(d1[a,1])
     if s0==s1:continue
     flags.add('distinct_symbol');local['different_symbols']+=1
     if ua0==ua1:local['different_symbol_same_terminal']+=1
     else:flags.add('different_terminal');local['different_terminal']+=1
     k0=np.array([samekeep(q,uq,a,ua0,j,int(ub[j])) for j in menu]);k1=np.array([samekeep(q,uq,a,ua1,j,int(ub[j])) for j in menu])
     if ua0==ua1:assert np.array_equal(k0,k1)
     if np.any(k0!=k1):flags.add('any_keep_changes')
     R0=vv[k0];R1=vv[k1]
     if np.any(R0!=R1):flags.add('any_changed_usefulness')
     us,vs=np.triu_indices(m,1);g=R0[us]-R0[vs];g1=R1[us]-R1[vs]
     if (g!=g1).any():flags.add('any_change_in_relative_usefulness')
     if ((g==0)!=(g1==0)).any():flags.add('strict_to_tie')
     if (g*g1<0).any():flags.add('strict_reverse')
    z.update(flags)
 return dict(i=i,counts=z,probes=local)
def val():
 with ProcessPoolExecutor(8) as ex:r=list(ex.map(one_validation,range(8)))
 total=Counter();pr=Counter()
 for x in r:total.update(x['counts']);pr.update(x['probes'])
 w=read(ROOT/'opportunity1'/'result.json')['witness'];assert total['roots']==w['n_roots'] and total['strict_reverse']==w['any_first_pair']
 dump(ROOT/'opportunity1'/'funnel.json',dict(counts=total,observed_probe_counts=pr,by_source=r,method='posthoc literal original samekeep, all observed proposals, same discovery and evaluation split; fixed holdout, no tuning'))
 print(total,pr)
def content():
 d=ROOT/'blind1';x=read(d/'audit.json');out={key:Counter() for key in ('long','short','oldprobe')};by=[]
 for src in sorted((d/'capture').iterdir()):
  if not src.is_dir():continue
  sub={key:Counter() for key in out}
  for dp in sorted(src.glob('*_blind')):
   for k in 'UT':
    for r in read(dp/(k+'_cases.json')):
     if 'q' not in r:continue
     uu=dict(r['third']['y'])
     if r['observer']:uu.update(r['observer']['y'])
     for key in out:
      f=r['F'][key];pre,other,a=f['pre'],f['other'],f['a'];u=r['second']['y'][str(a)];sym=symbol(u);pi=float(np.asarray(f['mass'])@(np.array(f['route'])==other));use=int(f['route'][sym]==other)
      q=r['q'];uq=r['first_test']['y'][str(q)][1];K=[samekeep(q,uq,a,u[1],b,uu[str(b)][1]) for b in (pre,other)];V=[sum(z['y'][str(j)][1] for z in r['held'])/8 if j>=0 else 0. for j in K];delta=V[1]-V[0];sub[key].update(n=1,actual=use,forecast=pi,read_minus_book=use*delta,independent_model_draw_minus_book=pi*delta,read_minus_independent=(use-pi)*delta)
  for key in out:out[key].update(sub[key])
  by.append(dict(source=src.name,metrics=sub))
 for key in out:assert abs(out[key]['read_minus_book']-x['families'][key]['realized'])<1e-9
 dump(d/'content.json',dict(metrics=out,by_source=by,method='post-lock exact expected result with a model-predicted but independent receipt; real K maintained; not a new online group'))
 print(out)
if __name__=='__main__':val() if sys.argv[1]=='validation' else content()

