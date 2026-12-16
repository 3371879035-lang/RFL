"""Post-hoc cross-read, no new simulator routes. Test independently fit signed-action scopes on exactly the common errors of a fixed four-model mixture."""
from lesson_receipt393 import *
from scopes393 import Program
from concurrent.futures import ProcessPoolExecutor
def job(i):
 r=H/'lesson1';c=js(r/'start.json')['cfg'];rs=r/str(i);md=glob(i);fs={k:load_f(i,k) for k in K};st={nm:js(H/'run1'/str(i)/(nm+'.json')) for nm in ['initial','frozen']};co=defaultdict(Counter);ex={}
 for j in range(4):
  d=rs/f'{j:03}_blind';z0=arr(d/'public_first.npz');src=arr(d/'before_lessons.npz');pp=js(d/'questions_and_possible_actions.json');ac=js(d/'issued_next_actions.json');Q={};rows={}
  # Construct all decisions without the target receipts.
  pre={tuple(q[1]):q[2:] for q in gziprows(d/'native.jsonl.gz') if q[0]=='prefix'}
  for k in K:
   z={s[2:]:v for s,v in z0.items() if s.startswith(k+'_')};hh=np.array([q['t'] for q in pp[k]]);n=len(hh);ps=z['p0'][hh];ii=np.arange(n);ov=np.zeros((n,2,len(LIVE_NAMES)),np.float32);ok=np.zeros((n,2),bool);nom=np.full((n,2),-1,int)
   for v,(h,p) in enumerate(zip(hh,ps)):
    key=tuple(z['ky'][h])+(z['ab'][h,p],);o,s,xe=pre[key];assert len(o)==5;ov[v,p]=livefeatures(o[3],o[4],s[3],xe[3]);ok[v,p]=True;nom[v,p]=o[4][9]
   x,b,menu,_,_=sx_view(fs[k],md[k],z,ov,nom,ok,hh,ps);assert np.array_equal(b,src[k+'_base'][hh]) and np.array_equal(menu,src[k+'_menu'][hh]);Q[k]=[(q['no_answer'],not q['expert_disagreement'],q['t'],ac[k][u]['decision_value']['a']) for u,q in enumerate(pp[k])];rows[k]=(menu,b,ps,z['g'][hh],{tag:Program(st[tag][k+'/inquire']['cur']).predict(x,b,menu)['action'] for tag in st})
  ends=js(d/'next_slate.json')
  for k in K:
   menu,b,ps,g,ms=rows[k]
   for v,(ans,cons,t,read) in enumerate(Q[k]):
    row=ends[k][v];y=score(row['B'],np.array(row['bt'][ps[v]]),g[v]);opts=[b[v],*np.where(~menu[v])[0]];can=max(y[opts])>y[ans]
    for tag,cmds in ms.items():
     a=int(cmds[v]);delta=int(y[a]-y[ans]);rdelta=int(y[a]-y[read])
     for reg,on in [('all',True),('consensus',cons),('consensus_missed',cons and can),('consensus_no_better',cons and not can)]:
      if on:co[k+'/'+tag+'/'+reg].update(n=1,changed=int(a!=ans),help=int(delta>0),hurt=int(delta<0),relative=delta,relative_to_used_answer=rdelta)
     if tag=='frozen' and cons and delta:
      lab=k+('/corrected' if delta>0 else '/misapplied')
      if lab not in ex:ex[lab]=dict(source=i,panel=j,target=row['root'],goal=int(g[v]),reference=row['B'],heads_pick=ans,new_request=a,terminal_under_heads=int(row['bt'][ps[v]][ans]),terminal_under_new=int(row['bt'][ps[v]][a]),delta=delta)
 return dict(i=i,comparisons=co,examples=ex)
def main():
 p=H/'lesson1'/'other_explanation';p.mkdir();T=defaultdict(Counter);E={}
 with ProcessPoolExecutor(max_workers=4) as ex:
  for v in ex.map(job,range(8)):
   put(p/f"{v['i']}.json",v)
   for k,o in v['comparisons'].items():T[k].update(o)
   for k,o in v['examples'].items():E.setdefault(k,o)
 put(p/'summary.json',dict(comparisons=T,examples=E))
if __name__=='__main__':main()
