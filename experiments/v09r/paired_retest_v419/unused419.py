"""Post-hoc saved-ticket accounting, without reallocating budget or changing the frozen readout.
Only the committed BEFORE-second routes and stop are used for the keep-or-skip certificate.
Future measurements describe opportunity and never affect that certificate."""
from report419 import *
def accounting(Z):
 if not Z:return dict(n=0)
 keep=[];steps=[];out=Counter();g=[];xsum=0.;other=[];sums=Counter()
 for r in Z:
  ss=r['picks']['pair'];q=r['route'];stop=r['stop'];pr=r['pre'];null=all(y==stop for a in q for y in a);t=np.asarray(r['Yhalf'])/16;u=t.mean(0);acts=np.asarray(r['actions'])[:,ss]
  if not null:continue
  assert all(np.asarray(q).ravel()==stop) and r['gap'][0]==0.;assert np.all(acts==stop);g.append(r['root']);steps.append(r['step'][0][ss]);sums['changes_vs_book']+=int(ss!=r['picks']['book']);sums['first_negative']+=int(r['receipt'] in (0,1));sums['first_tied']+=int(r['receipt'] in (2,3,4,5));sums['first_positive']+=int(r['receipt'] in (6,7));assert np.all(u[acts]==u[stop]);alt=[a for a in (0,1,2) if a!=stop]
  out['alternative_above_stop_on_32']+=int(max(u[alt])>u[stop]);out['at_least_one_same_alternative_above_stop_in_both_16s']+=int(any(np.all(t[:,a]>t[:,stop]) for a in alt));out['no_alternative_better_on_32']+=int(max(u[alt])<=u[stop])
  for j in (0,1):
   order=[stop]+alt;best=order[int(np.argmax(t[j,order]))];xsum+=(t[1-j,best]-t[1-j,stop])/2
  other.append(np.max(u[alt])-u[stop])
 return dict(n=len(Z),structurally_identical_to_stop=len(g),same_actions_on_four=len(g)*4,saved_primary_episodes_charged_as_tickets=len(g),saved_primary_steps=int(sum(steps)),actually_spent_primary_steps=int(sum(r['step'][0][r['picks']['pair']] for r in Z)),funded_minus_these=len(Z)-len(g),counts=sums,alternate_opportunity=out,exploratory_split_select_then_test_minus_stop=xsum/len(g) if g else None,case_ids=g)
if __name__=='__main__':
 o=P19/sys.argv[1];R=getrows(o,read(o/'audit.json'));z={k:accounting([r for r in R if r['inc']==h]) for k,h in [('open',0),('supported',1)]};dump(o/'unused_inquiry.json',z);print([{k:v for k,v in x.items() if k!='case_ids'} for x in z.values()])

