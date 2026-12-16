"""Contrast-only split search. Exact source/roots/order/outputs of the existing 20min learner, not more experience."""
from field391 import *
from program391 import Tree,rfeatures,eye
from agent391 import Actor
from stream391 import session,signed
from concurrent.futures import ProcessPoolExecutor
import argparse,time
def rdnp(p):
 with np.load(p) as f:return {k:f[k] for k in f.files}
def changed_fit(D,c,gen):
 pre,obs,arr,nom,g,bits,second=[D[k] for k in ('pre','obs','arr','nom','g','bits','second')];cat=categories(bits,g);sel=arr&~second[:,None];x=rfeatures(pre,obs,'live')[sel];p=eye(cat[sel],4);y=p.reshape(len(p),20)
 # Sole difference to Program.fit('live'): split on relative outcome contrasts only; still fit FULL outcome forecasts.
 sig=(p[:,1:]-p[:,:1]).reshape(len(p),16);md=Program('live',Tree.fit(x,y,sig,np.tile([1.,0,0,0],5),c),Tree.zero([0.]),gen);use=np.flatnonzero(second)
 if len(use):
  a=md.respond(pre[use],obs[use],arr[use],nom[use])[0];q=util(cat[use])[np.arange(len(use))[:,None],np.arange(2),a+1];v=(q[:,1]-q[:,0])[:,None];md.first=Tree.fit(pre[use,0],v,v,np.zeros(1),c)
 return md
def describe(md,c):
 nodes=md.resp.nodes;z=Counter();lam=c['parent_mass']
 for v in nodes:
  if 'left' not in v:continue
  def emp(j):
   q=nodes[j];return ((q['n']+lam)*np.asarray(q['value'])-lam*np.asarray(v['value']))/q['n']
  d=(emp(v['left'])-emp(v['right'])).reshape(5,4);b=float((d[0]**2).sum());a=float(((d[1:]-d[:1])**2).sum());z.update(splits=1,prognosis_larger=int(b>a),prognosis_only=int(a<1e-12 and b>1e-12))
 return z
def getdata(src,i,tag,c):
 q=src/str(i);f=read(q/(tag+'.json'));gs={k:f[k]['current_live']['gen'] for k in K};ids={k:read(q/f'generation_{gs[k]:03}_fit_roots.json')[k] for k in K};need={k:set(v) for k,v in ids.items()};store={k:{} for k in K}
 for j in range(max(gs.values())*c['cycle']):
  if j%c['cycle']>=c['cycle']-c['validation_waves']:continue
  p=q/f'{j:03}_practice';F=rdnp(p/'before_first.npz');O=rdnp(p/'before_terminal.npz');T=rdnp(p/'terminal_bits.npz')
  for k in K:
   t=k+'_';ii=O[t+'sel'];r=F[t+'ids'][ii]
   for l,h in enumerate(ii):
    root=int(r[l])
    if root not in need[k]:continue
    assert root not in store[k];store[k][root]=dict(pre=F[t+'pre'][h],obs=O[t+'obs'][h],arr=O[t+'arr'][h],nom=O[t+'nom'][h],g=F[t+'g'][h],bits=T[t+'bits'][l],second=F[t+'second'][h])
 out={}
 for k in K:
  assert set(store[k])==need[k] and len(ids[k])==len(need[k]);D={nm:np.asarray([store[k][v][nm] for v in ids[k]]) for nm in ('pre','obs','arr','nom','g','bits','second')};md=changed_fit(D,c,gs[k]);orig=Program.load(f[k]['current_live']);out[k]=dict(original=orig.state(),relative=md.state(),original_split_mass=describe(orig,c),relative_split_mass=describe(md,c),roots=ids[k],second=int(D['second'].sum()),response_reached=int((D['arr']&~D['second'][:,None]).sum()))
 return out
def srcjob(arg):
 i,src,r,tag,c,w=arg;B.setup_cpu();torch.set_num_threads(1);study=Study391(i,c,r);d=study.d;z=getdata(src,i,tag,c);save(d/'matched_programs_before_new_trials.json',z);actors={k:{'baseline':Actor(None,0),'original':Actor(Program.load(z[k]['original']),None),'relative':Actor(Program.load(z[k]['relative']),None)} for k in K}
 co=Counter();scores=defaultdict(Counter);comp=defaultdict(Counter);ex={};local={};tree=Counter()
 for k in K:tree.update(z[k]['original_split_mass'])
 for ph,n in [('trial',1),('blind',1 if w else 2)]:
  for j in range(n):
   sites,P,up=study.s.public_sites(ph,j);bill=ph+'/';co.update({bill+'up_'+k:v for k,v in up.items()});dd=d/f'{j:03}_{ph}';out={};R={}
   for k in K:
    v=sites[k];ab,ca,pr=study.candidates(k,v);g=v['g'];out[k]=v,ab,ca,pr;R.update({k+'_root':v['ids'],k+'_ab':ab,k+'_goal':g,k+'_g0':ca})
   dump(dd/'stage3_menu.npz',R)
   with gzip.open(dd/'physical_policy_episodes.jsonl.gz','xt',encoding='utf8',compresslevel=1) as ff:
    for k,(v,ab,ca,pr) in out.items():
     ys=Counter()
     for h in range(len(ab)):
      id0=int(v['ids'][h]);gg=int(v['g'][h]);ctx=dict(O=v['O'][h],Q=v['Q'][h],A=v['A'][h],ab=ab[h],g=gg,case=bool(ca[h]),belief=pr[h,0,-6:]);rows={}
      for role,actor in actors[k].items():
       events=[];record=session(study,id0,v['ky'][h],ctx,actor,events.append);record['public_events']=events;rows[role]=record;co[bill+'sessions']+=1;co[bill+'steps']+=record['steps']
      b=rows['baseline']['bits'];y={m:signed(b,r0['bits'],gg) for m,r0 in rows.items()};assert y['baseline']==0
      if ph=='blind':y['selected']=y[local[k]]
      for m,val in y.items():ys[m]+=val;scores[ph+'/'+k+'/'+m].update(n=1,safe=val>0,lost=val<0,net=val)
      orig,rel=rows['original'],rows['relative'];dd0=y['relative']-y['original'];diff=orig['commands']!=rel['commands'];assert diff or not dd0;zz=comp[ph+'/'+k];same1=orig['commands'][0]==rel['commands'][0];zz.update(n=1,changed=diff,better=dd0>0,worse=dd0<0,equal_changed=diff and not dd0,net=dd0,same_first=same1,same_first_better=same1 and dd0>0,same_first_worse=same1 and dd0<0,same_first_net=dd0 if same1 else 0)
      rec=dict(i=i,k=k,root=id0,g=gg,policies=rows,Y=y);ff.write(json.dumps(rec,separators=(',',':'))+'\n')
      if ph=='blind' and dd0:ex.setdefault(k+('/better' if dd0>0 else '/worse'),rec)
     if ph=='trial':local[k]='relative' if ys['relative']>ys['original'] else 'original'
   study.s.free(P)
  if ph=='trial':save(d/'adopt_local_before_blind.json',local)
 v=dict(cost=co,scores=scores,compare=comp,choice=local,original_structure=tree,examples=ex);save(d/'summary.json',v);return v
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');w=ap.parse_args().wire;src=E/('wire1' if w else 'run1');cfg=read(src/'start.json')['cfg'];cfg.update(phases=dict(practice=240,trial=240 if w else 600,blind=240 if w else 600),starts=dict(practice=1641000000,trial=1667000000 if w else 1647000000,blind=1673000000 if w else 1653000000));tag='frozen' if w else 'time_1200';r=E/('contrast_wire1' if w else 'contrast1');r.mkdir();save(r/'start.json',dict(cfg=cfg,matched=tag,pins=B.pin([E/'ACTION_CONTRAST.md',E/'program391.py',E/'agent391.py',E/'stream391.py',Path(__file__)]+[src/str(i)/(tag+'.json') for i in cfg['sources']])));s=time.monotonic();ok=False;tot=Counter();scores=defaultdict(Counter);cmp=defaultdict(Counter);cases={};ch=Counter();tree=Counter()
 try:
  with ProcessPoolExecutor(max_workers=min(3,len(cfg['sources']))) as pool:
   for z in pool.map(srcjob,[(i,src,r,tag,cfg,w) for i in cfg['sources']]):
    tot.update(z['cost']);tree.update(z['original_structure'])
    for k,v in z['scores'].items():scores[k].update(v)
    for k,v in z['compare'].items():cmp[k].update(v)
    for k,v in z['examples'].items():cases.setdefault(k,v)
    ch.update(k+'/'+v for k,v in z['choice'].items())
  save(r/'summary.json',dict(cost=tot,scores=scores,compare=cmp,choice=ch,original_structure=tree,examples=cases));ok=True
 finally:save(r/'exit.json',dict(complete=ok,seconds=time.monotonic()-s))
if __name__=='__main__':main()
