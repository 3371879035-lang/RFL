"""Post-result illustration, selected from the two weight-changing decisions with own prior evidence, not statistical evidence."""
from report421 import *
from source421 import targets,rec
def run():
 o=P/'exam1';rs=loadrows(o);r=next(r for r in rs if (r['id'],r['i'],r['k'],r['u'])==(582144105241,1,'U','29:20'));p=r['card'];q=p['newq'];j=r['tar'][q];v=read(o/'capture'/str(r['i'])/f"window_{r['w']}_{r['k']}"/'records.json')['rows'][r['u']];oldhist=[rec(v[t],v[key])[1] for t,key in [('one','q'),('two','a'),('three','b')] if v[key]==j]+([int(DU[p['firstobs']])] if p['first']==q else []);o2=r['obs'][0][q];ix=D[o2];a=r['actions'][0]
 out=dict(scope='post-result illustration, not a new observation',root=r['id'],source=r['i'],window=r['w'],track=r['k'],public_case=r['u'],chosen_side=q,stored_program=j,previous_observed_signed_deltas=oldhist,first_was_side=p['first'],paid_receipt=o2,paid_signed_delta=int(DU[o2]),P_history=p['h5'][q][ix],P_local=p['l'][q][ix],pre_local_weight=p['g'],post_local_weight=p['gpost'][q][o2],pre_utilities=p['pre'],post_utilities=p['post'][q][o2],kept=a['new'],kept_without_odds_update=a['new_fixedtrust'],future_average_halves=(np.array(r['Yhalf'])/16).tolist())
 assert oldhist==[0,0] and a['new']==-1 and a['new_fixedtrust']==q;dump(o/'local_case.json',out);print(out)
if __name__=='__main__':run()
