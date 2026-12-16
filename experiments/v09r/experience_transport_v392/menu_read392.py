"""No simulator: re-read the previously named menu bottleneck; check submitted native menus and actual whole outcomes."""
from common392 import *
from concurrent.futures import ProcessPoolExecutor
import argparse

def incr(q,**vals):q.update({k:int(v) for k,v in vals.items()})
def oldscope(parent):
 D=defaultdict(Counter)
 for i in range(8):
  for j in range(2):
   d=parent/str(i)/f'{j:03}_blind'
   for k in K:
    f=arr(d/(k+'_before_earlier_action.npz'));o=arr(d/(k+'_before_terminal.npz'));out=arr(d/(k+'_actual.npz'));bits=out['bits'];y=yscore(out['B'][:,None,None],bits,f['g'][:,None,None]);u=f['u'];ii=np.arange(len(u));vals=o['v'].reshape(-1,2,3,4);inc=np.maximum(0,o['inc']);pred=vals.argmax(3);pred=np.where(np.take_along_axis(vals,np.broadcast_to(inc[:,:,None,None],pred.shape+(1,)),3)[...,0]==vals.max(3),inc[:,:,None],pred);menu=np.concatenate([inc[:,:,None],pred],axis=2);allow=np.take_along_axis(y,menu,2).max(2);mx=y.max(2);own=out['own'];nat=mx[ii,u];alt=mx[ii,1-u];reach=o['reach'].all(1);mask=reach&(nat<=own)&(alt>own);weak=out['other'];eligible=reach&(nat>own)
    incr(D[k],n=len(ii),only_early=mask.sum(),alt_outside=(mask&(allow[ii,1-u]<=own)).sum(),alt_in_but_late_misses=(mask&(allow[ii,1-u]>own)&(weak<=own)).sum(),alt_realizable=(mask&(weak>own)).sum(),actually_gained=(mask&(out['early']>own)).sum(),natural_possible=eligible.sum(),outside_natural=(eligible&(allow[ii,u]<=own)).sum(),in_natural_but_gate_misses=(eligible&(allow[ii,u]>own)&(out['late']<=own)).sum(),natural_gained=(eligible&(out['late']>own)).sum())
 return D
def src(arg):
 r,i,panels=arg;d=r/str(i);choices=js(d/'selection_before_blind.json');co=Counter();S=defaultdict(Counter);D=defaultdict(Counter);EX={}
 for p,j in [('trial',0)]+[('blind',v) for v in range(panels)]:
  loc=d/f'{j:03}_{p}';pre={};N={}
  with gzip.open(loc/'physical.jsonl.gz','rt',encoding='utf8') as ff:
   for row in map(json.loads,ff):
    kind,ky=row[:2];ky=tuple(ky)
    if kind=='prefix':
     ob,sub,xe=row[2:];pre[ky]=ob,sub,xe;co[p+'/prefix_steps']+=len(sub)
    else:
     bz,tr,rc=row[2:];ob,sub,xe=pre[ky[:-1]];assert [v[0]+[v[1]] for v in tr[:4]]==ob[:4] and [v[1] for v in rc[:4]]==sub and [v[2] for v in rc[:4]]==xe;assert len(ob)==4 or (tr[4][0]+[tr[4][1]]==ob[4] and rc[4][1]==(ob[4][9] if ky[-1]<0 else ky[-1]));N[ky]=bz;co[p+'/routes']+=1;co[p+'/steps']+=len(tr)
  with gzip.open(loc/'uninterrupted.jsonl.gz','rt',encoding='utf8') as sf:W={(row['k'],row['h']):row for row in map(json.loads,sf)}
  assert len(W)>0;co[p+'/sessions']+=len(W);co[p+'/session_steps']+=sum(h['steps'] for h in W.values());used=set()
  for k in K:
   f=arr(loc/(k+'_before_first.npz'));o=arr(loc/(k+'_before_terminal.npz'));out=arr(loc/(k+'_outcomes.npz'));ids=f['ids'];ix=np.arange(len(ids));u=f['u'];g=f['g'];ab=f['ab'];inc=o['inc'];nom=o['nom'];reach=o['reach'];bits=out['bits']
   for h in ix:
    for a in (0,1):
     key=tuple(f['ky'][h])+(ab[h,a],);ob,sub,xe=pre[key];assert (len(ob)==5)==reach[h,a]
     for cmd in range(4):
      key0=key+(-1 if not reach[h,a] or cmd==nom[h,a] else cmd,);assert bits[h,a,cmd]==N[key0];used.add(key0)
   for h,who in zip(f['audit'],f['who']):
    pz=W[k,int(h)];name=('old','literal','expanded')[int(who)];s,req=o[name+'_whole'][h];assert pz['name']==name and pz['root']==ids[h] and pz['first']==s and f[name][h,1]==s and (not reach[h,s] or pz['request4']==req) and pz['end']==bits[h,s,req]
   B=bits[ix,0,np.maximum(nom[:,0],0)];assert np.array_equal(B,out['B']);Y=yscore(B[:,None,None],bits,g[:,None,None]);own=Y[ix,u,inc[ix,u]];assert np.array_equal(own,out['own'])
   for nm in (name for name in out if name not in ('bits','B')):
    h,ac=o[nm].T;yy=Y[ix,h,ac];assert np.array_equal(yy,out[nm])
    if nm.endswith('_late'):assert np.array_equal(h,u)
    if nm in ('old_whole','expanded_whole','literal_whole'):assert np.array_equal(h,f[nm.split('_')[0]][:,1])
    if nm.startswith('chosen_'):mode=nm.split('_')[1];assert np.array_equal(o[nm],o[choices[k+'/'+mode]+'_'+mode])
    incres=yy-own;incr(S[p+'/'+k+'/'+nm],n=len(ix),net=yy.sum(),safe=(yy>0).sum(),lost=(yy<0).sum(),relative=incres.sum(),help=(incres>0).sum(),hurt=(incres<0).sum())
   for mode in ('late','whole'):
    delta=out['expanded_'+mode]-out['old_'+mode]
    if p=='trial':assert choices[k+'/'+mode]==('expanded' if delta.sum()>0 else 'old')
    else:incr(D[k+'/'+mode],n=len(ix),net=delta.sum(),better=(delta>0).sum(),worse=(delta<0).sum())
   if p=='blind':
    menu=o['old_menu'][ix,u];new=o['expanded_late'][:,1];old=o['old_late'][:,1];late=Y[ix,u];delta=out['expanded_late']-out['old_late'];nov=(menu!=new[:,None]).all(1);attain=late.max(1)>own;blocked=attain&(np.take_along_axis(late,menu,1).max(1)<=own);support=reach[ix,u]
    for name,mask in [('all',support),('old_could_not_help',support&blocked),('old_could_help',support&attain&~blocked),('no_gain_available',support&~attain)]:
     v=EX.setdefault(k+'/'+name,Counter());incr(v,n=mask.sum(),novel_action=(mask&nov).sum(),novel_help=(mask&nov&(delta>0)).sum(),novel_hurt=(mask&nov&(delta<0)).sum(),help_vs_own=(mask&(out['expanded_late']>own)).sum(),net_vs_old=delta[mask].sum())
  assert used==N.keys()
 return co,S,D,EX
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');w=ap.parse_args().wire;r=E/('menu_wire1' if w else 'menu1');assert js(r/'exit.json')['complete'];c=js(r/'start.json')['cfg'];old=js(r/'summary.json');D={s:defaultdict(Counter) for s in ('policies','comparison','opportunity')};co=Counter();allout=r/'physical_readback.json'
 with ProcessPoolExecutor(max_workers=min(5,len(c['sources']))) as p:
  for C,*ds in p.map(src,[(r,i,1 if w else 2) for i in c['sources']]):
   co.update(C)
   for out,tables in zip(D.values(),ds):
    for key,v in tables.items():out[key].update(v)
 for nm,z in co.items():assert z==old['counts'][nm]
 for tag,tables in D.items():
  for nm,z in tables.items():assert z==old[tag][nm]
 put(allout,dict(counts=co,**D,choices=old['choices'],examples=old['examples'],historical_fact1_diagnosis=oldscope(E/'fact1') if not w else {}))
if __name__=='__main__':main()
