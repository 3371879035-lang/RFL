"""Public model inspection, no live experiment: does the frozen belief model even represent a positive effect?
For a fixed case and prior, posterior utilities after any sequence of visible results are convex combinations
of the SAME latent utilities. max_z U_z <= 0 rules out a positive posterior for that candidate under this representation."""
from exam419 import *
from actor418 import DU
from audit416 import frames
def work(args):
 i,o,exroot=args;M=oldactor(False);out=[];eg=None
 with gzip.open(o/'stored'/f'{i}.json.gz','rt',encoding='utf8') as f:xs=json.load(f)
 for w in range(16):
  for k in 'UT':
   Z=[r for r in xs if r['k']==k and r['w']==w and all(v==r['stop'] for q in r['route'] for v in q)]
   if not Z:continue
   folder=o/'capture'/str(i)/f'window_{w}_{k}';R,*_=frames(folder,k);dd=read(folder/'records.json')['rows']
   for r in Z:
    u=r['u'];wi=int(u.split(':')[0]);v=dd[u];tr=R[wi][k,v['first'][0]][0][9];ps=programs(v['opts']);cx,xx=encode(tr,v['g'],v['opts'],ps);root,px,c=pack(v,cx,xx,ps);inc=r['inc'];prior,L=M.prepare(root,px,c,inc);U=(L@DU)[0];mx=U.max(0);mn=U.min(0);s=r['first'];t=r['receipt'];j=s if not r['picks']['pair'] else 1-s;h=[(s,t)];pp=M.view((prior,L),inc,h);ss=r['obs'][0][r['picks']['pair']];post=M.view((prior,L),inc,h+[(j,ss)]);q=pp['q'][0];like=L[0,:,j,ss];m=q@U[:,j];den=q@like;cov=q@((U[:,j]-m)*(like-den));upd=cov/den;assert abs(upd-(post['v'][0,j]-m))<1e-8
    yh=np.array(r['Yhalf'])/16;nat=yh[:,1:] if s==0 else yh[:,[2,1]];out.append(dict(h=inc,positive_support=(mx>0).tolist(),observed_native32=nat.mean(0).tolist(),both_halves_positive=(nat.min(0)>0).tolist(),bounds=[mn.tolist(),mx.tolist()]))
    if r['root']==exroot and (i,k,w,u)==(0,'T',10,'20:75'):
     eg=dict(id=r['root'],num_components=len(U),lower=mn.tolist(),upper=mx.tolist(),positive_components_per_candidate=(U>0).sum(0).tolist(),positive_chosen_component_mass_before_second=float(q[U[:,j]>0].sum()),positive_chosen_component_mass_after_second=float(post['q'][0,U[:,j]>0].sum()),candidate_upper_after_one_more_possible_visible_result_from_now=pp['vv'][0,j,:,j].max(),signed_update=float(upd),p_of_receipt=float(den))
 return out,eg
if __name__=='__main__':
 o=P19/'exam1';ex=read(o/'example_blocked_revision.json')['id']
 with ProcessPoolExecutor(8) as pool:p=list(pool.map(work,[(i,o,ex) for i in range(8)]))
 V=sum([z[0] for z in p],[]);rs={}
 for h in (0,1):
  rows=[z for z in V if z['h']==h];P=np.array([z['positive_support'] for z in rows]);pos=np.array([z['observed_native32'] for z in rows])>0;tw=np.array([z['both_halves_positive'] for z in rows]);rs[str(h)]=dict(n=len(rows),no_positive_latent_for_either=int((~P.any(1)).sum()),one_candidate_positive_support=int((P.sum(1)==1).sum()),both_positive_support=int(P.all(1).sum()),candidate_with_positive_observed32=int(pos.sum()),such_candidates_without_positive_latent=int((pos&~P).sum()),such_cases_without_positive_latent_for_either=int((pos.any(1)&~P.any(1)).sum()),candidate_with_same_positive_both_halves=int(tw.sum()),such_consistent_candidates_without_positive_latent=int((tw&~P).sum()))
 report=dict(scope='Only paid cases whose two decision tables equal their stop for all receipts. Latent bound is relative to ORIGINAL, not to the incumbent; more tickets at fixed root and representation cannot exceed component extrema. Observed 32-tape means are finite, not true utilities.',strata=rs,example=next(z[1] for z in p if z[1] is not None));dump(o/'latent_support.json',report);print(encode_json(report))

