"""Unpack the two real experiments and held conditional actions. No model fit, simulator call, or changes to study outputs."""
from lesson_receipt393 import *
from concurrent.futures import ProcessPoolExecutor
def readcase(arg):
 r,i,c,w=arg;root=r/str(i);D=defaultdict(Counter);questions=defaultdict(Counter);C0=Counter();x={}
 for j in range(1 if w else 4):
  d=root/f'{j:03}_blind';z=arr(d/'public_first.npz');f=arr(d/'before_lessons.npz');plans=js(d/'questions_and_possible_actions.json');paid=js(d/'actual_lessons.json');go=js(d/'issued_next_actions.json');obs=js(d/'next_first_attempts.json');out=js(d/'next_slate.json');solo={};term={};prefix={};used=set()
  for rid,kind,*v in gziprows(d/'first_tries.jsonl.gz'):solo.setdefault(tuple(rid),[]).append((kind,v))
  for typ,key,*val in gziprows(d/'native.jsonl.gz'):
   if typ=='prefix':prefix[tuple(key)]=val
   else:
    bb,tr,rc=val;assert len(rc)==min(5,len(tr)) and tr[0][0][0]==0 and [a[2] for a in rc]==[a[2] for a in tr[:len(rc)]];term[tuple(key)]=bb,len(tr)
  C0.update(physical_routes=len(term),physical_steps=sum(v[1] for v in term.values()),prefix_steps=sum(len(v[1]) for v in prefix.values()))
  for k in K:
   ids=z[k+'_ids'];p=z[k+'_p0'];g=z[k+'_g'];ky=z[k+'_ky'];ab=z[k+'_ab'];m=f[k+'_menu'];b=f[k+'_base'];nom=f[k+'_nom'];pr=f[k+'_atoms'];dy=f[k+'_delta'];occupied=set()
   def check(h,v,cmds):
    key=tuple(ky[h]);sl=p[h];pk=key+(ab[h,sl],);ref=key+(ab[h,0],-1);o,s,e=prefix[pk];assert np.array_equal(past(o,s,e),z[k+'_past'][h]) and v['root']==ids[h] and v['g']==g[h] and term[ref][0]==v['B'] and len(o)==5;keys={ref}
    for a in set(cmds):
     aa=pk+(-1 if a==nom[h,sl] else a,);keys.add(aa);assert v['bt'][sl][a]==term[aa][0]
    assert keys==set(map(tuple,v['keys'])) and v['bill']==sum(term[kk][1] for kk in keys);used.update(keys)
   for u,q in enumerate(plans[k]):
    s=q['s'];t=q['t'];assert t!=s and not ({t,s}&occupied);occupied.update((s,t));fc=candidates(pr[s],m[s],b[t],dy[t],m[t]);assert all(q[nm]==y for nm,y in fc.items());assert ids[s]==q['source_root'] and ids[t]==q['target_root'] and ids[t]!=ids[s]
    thispaid=paid[k][u];issued=go[k][u];nopath=issued['no_answer']['a'];full=out[k][u];check(t,full,range(4));y=score(full['B'],np.asarray(full['bt'][p[t]]),g[t])
    for nm in ('disagreement','decision_value'):
     a=q[nm]['a'];lesson=thispaid[nm];rc=lesson['receipt'];check(s,rc,(b[s],a));bt=rc['bt'][p[s]];actual=int(changes(np.array(bt[b[s]]),np.array(bt[a])));ans=actual in q[nm]['S'];p1=np.array(q[nm]['p']);post=p1 if ans else 1-p1;assert lesson['fact']==actual and lesson['yes']==ans and np.allclose(issued[nm]['w'],post/post.sum()) and issued[nm]['a']==q[nm]['yes' if ans else 'no'];qst=questions[k+'/'+nm];qst.update(n=1,no_value=int(q[nm]['V']<=1e-10),answers_differ=int(q[nm]['yes']!=q[nm]['no']),last_action_disagreement=int(q['expert_disagreement']),positive_value_available=int(q['positive_value']),purchased_same_literal_as_rival=int(q['decision_value']['a']==q['disagreement']['a']),actual_nochange=int(actual==4),question_is_unchanged=int(q[nm]['S']==[4] or q[nm]['S']==[0,1,2,3,5,6,7,8]));qst['predicted_value_sum']+=q[nm]['V']
    for nm,info in obs[k][u].items():
     a=issued[nm]['a'];rows=solo[k,t,nm,int(ids[t])];assert [r0 for r0,_ in rows]==['first','late','end'];first,late,seen=[v for _,v in rows];bs,L,trace,sb,xe=seen;assert first[0]==p[t] and info['p']==p[t] and late[4]==a==info['cmd'] and bs==info['bits']==full['bt'][p[t]][a] and len(trace)==L==info['steps'] and sb[4]==a and xe==[zz[2] for zz in trace[:len(xe)]] and late[2]==trace[4][0]+[trace[4][1]];pay=0 if nm=='old' else thispaid['decision_value' if nm=='no_answer' else nm]['receipt']['bill'];delta=y[a]-y[nopath];delta0=y[a]-y[b[t]];D[k+'/'+nm].update(n=1,changed=int(a!=nopath),helped=int(delta>0),harmed=int(delta<0),net_vs_ignore=int(delta),net_vs_old=int(delta0),probe_steps=pay,one_path_steps=L,would_help_on_original=int(delta0>0),would_harm_on_original=int(delta0<0));C0.update(first_attempts=1,first_steps=L)
   assert len(occupied)==2*len(plans[k])
  assert used==set(term)
 summary=js(root/'summary.json');assert D==summary['actions'];return dict(i=i,actions=D,questions=questions,physical=C0)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');w=ap.parse_args().wire;r=H/('lesson_wire2' if w else 'lesson1');c=js(r/'start.json')['cfg'];assert js(r/'exit.json')['complete'];d=r/'readback';d.mkdir();Q=defaultdict(Counter);D=defaultdict(Counter);out=Counter()
 with ProcessPoolExecutor(max_workers=min(4,len(c['sources']))) as pp:
  for q in pp.map(readcase,[(r,i,c,w) for i in c['sources']]):
   put(d/(str(q['i'])+'.json'),q);out.update(q['physical'])
   for k,s in q['questions'].items():Q[k].update(s)
   for k,s in q['actions'].items():D[k].update(s)
 assert D==js(r/'summary.json')['actions'];put(d/'summary.json',dict(actions=D,questions=Q,physical=out))
if __name__=='__main__':main()
