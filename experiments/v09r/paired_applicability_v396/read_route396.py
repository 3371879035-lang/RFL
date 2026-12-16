from relative396 import *
from concurrent.futures import ProcessPoolExecutor
def parse(d,f,finish):
 data={}
 with gzip.open(d/f,'rt',encoding='utf8') as s:
  for l in s:
   r=json.loads(l)
   if r[0]==finish:
    assert r[1] not in data;data[r[1]]=r
 return data
def pull(arg):
 root,i,cfg=arg;d0=root/str(i);ms=defaultdict(Counter);acpt=defaultdict(Counter);cmp=defaultdict(Counter);physical=Counter();seen={k:set() for k in K};saved=js(d0/'learned_route.json');earliest={};choice0=js(d0/'frozen_choices.json')
 for ph,j in [('trial',0)]+[('blind',j) for j in range(cfg['blind_panels'])]:
  d=d0/f'{j:03}_{ph}';plans=js(d/'issued_early.json')['plans'];ask=js(d/'late_before_service.json');fn=js(d/'real_programs.json');selection=js(d/'tested_before_adopt.json');ord=js(d/'service.json');Z=arr(d/'public_before.npz');P=parse(d,'paths.jsonl.gz','finish');refs=parse(d,'references.jsonl.gz','finished');co=js(d/'cost.json');assert len(P)+len(refs)==co['episodes'] and sum(len(a[7]) for a in P.values())+sum(len(a[8]) for a in refs.values())==co['steps'];used=set();usedr=set();physical.update(co)
  for k in K:
   z=pubz(Z,k);labels=plans[k]['early'];late=ask[k]['asked'];O={ (p['h'],p['u']):p for p in ask[k]['prefix']};ids=set(map(int,z['ids']));past=set(saved[k+'/directed']['roots']+saved[k+'/ordinary']['roots']);assert len(ids)==len(z['ids']) and not ids&(seen[k]|past);seen[k].update(ids);score=Counter()
   for h,row in enumerate(fn[k]):
    ref=ord[k][h]['ref'];r=refs[ref['id']];usedr.add(ref['id']);rt=int(z['ids'][h]);assert r[2:5]==[k,h,rt] and r[7]==ref['bit'] and len(r[8])==ref['steps'];paths=row['branches'];g=z['g'][h];u0=labels['natural'][h];uu=set()
    for tag,ob in paths.items():
     u,a=map(int,tag.split('/'));y=P[ob['id']];uu.add(u);used.add(ob['id']);assert y[2:7]==[k,h,rt,a,ob['bit']] and len(y[7])==ob['steps'] and (len(y[7])<=4 or y[8][4]==u) and (len(y[7])<=5 or y[8][5]==a);s=O[h,u]
     if s['nat']>=0:assert s['o5']==y[7][5][0]+[y[7][5][1]] and s['exec4']==y[9][4]
    assert uu==(set(map(int,np.flatnonzero(z['legal'][h]))) if z['reach'][h] else {u0})
    def y(u,a):return uof(r[7],paths[f'{u}/{a}']['bit'],g)
    yy={nm:y(u[h],late[nm][h]) for nm,u in labels.items()};assert yy==row['values'];score.update(yy)
    if ph=='blind':
     for role in ('directed','ordinary'):
      key=k+'/'+role+'/';names=['full','relative','constant','half','unlearned_cost','fixed_early','selected','natural','original','frozen']
      def nm(n):return n if n in ('natural','original','frozen') else role+'/'+n
      for n in names:
       name=nm(n);v=yy[name];u=labels[name][h];row0=ms[key+n];row0.update(n=1,early_changes=int(u!=u0),rel_natural=v-yy['natural'],rel_old=v-yy[nm('full')],rel_fixed=v-yy[nm('fixed_early')],rel_constant=v-yy[nm('constant')],rel_half=v-yy[nm('half')],help_vs_old=int(v>yy[nm('full')]),harm_vs_old=int(v<yy[nm('full')]))
      for other in ('full','fixed_early','constant','half','unlearned_cost'):
       n0=nm('relative');n1=nm(other);a,b=labels[n0][h],labels[n1][h];kd=y(a,O[h,a]['nat'])-y(b,O[h,b]['nat']);dd=yy[n0]-yy[n1];cmp[key+other].update(n=1,early_changed=int(a!=b),natural_component=kd,response_component=dd-kd,total=dd)
   assert dict(score)==selection[k]['scores']
   for role in ('directed','ordinary'):
    opts=(role+'/retained','natural','original','frozen',role+'/fixed_early',role+'/full',role+'/constant',role+'/relative')
    if ph=='trial':
     win=max(opts,key=score.get);assert win==selection[k]['retain'][role]['best'];acpt[k+'/'+role][win]+=1
    else:assert not selection[k]['retain'] and plans[k]['selected'][role]==choice0[k+'/'+role]
  assert used==set(P) and usedr==set(refs)
 assert dict(physical)==js(d0/'end.json')['cost'];return dict(metrics=ms,comparison=cmp,adopted=acpt,physical=physical)
if __name__=='__main__':
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');w=ap.parse_args().wire;root=HERE/('route_wire1' if w else 'route1');assert js(root/'exit.json')['complete'];cfg=js(root/'start.json')['cfg'];dst=root/'readout';dst.mkdir();res={s:defaultdict(Counter) for s in ['metrics','comparison','adopted']};tot=Counter()
 with ProcessPoolExecutor(max_workers=min(4,len(cfg['sources']))) as pool:
  for i,z in zip(cfg['sources'],pool.map(pull,[(root,i,cfg) for i in cfg['sources']])):
   put(dst/(str(i)+'.json'),z);tot.update(z['physical'])
   for s,dd in res.items():
    for k,v in z[s].items():dd[k].update(v)
 put(dst/'all.json',dict(**res,physical=tot))
