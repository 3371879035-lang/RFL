"""Post-hoc diagnosis, no retraining/selection: a scope label omits the direction of the action's effect."""
from env435 import HOME,rd,wr,DECODE
import numpy as np,gzip,json
from collections import defaultdict,Counter
def main():
 o=HOME/'field';rr=[];same=[];connections=defaultdict(lambda:defaultdict(list));cv=Counter();ex=[]
 for w in rd(o/'audit.json')['workers']:
  with gzip.open(o/f"verified_{w['i']}.json.gz",'rb') as f:
   for r in json.load(f):
    c=DECODE[np.asarray(r['C'])];net=(c[:,:,0]-c[:,:,1]).sum(0);d=r['ticket']['chosen'];j,b=divmod(d,2);z=np.array(r['Z']).reshape(4,8,4)//12;h=(z!=4).any(1).reshape(4,2,2)@np.array([1,2]);dy=DECODE[z[:,:,d]].sum(1);s=(dy[:,0]-dy[:,1]);mt=r['rules'];a=r['locks']['active']['act'];p=r['pros']['active']['nom'];chk=r['verify'][str(p)];sign=np.sign(net[p-1]);q=int(chk//3-chk%3);later=np.sign(net)
    cv.update(all_cases=1,any_later_better=int(net.max()>0),any_later_better_and_keeps_old=int(net.max()>0 and a==0),nominates_later_positive=int(sign>0),nominates_later_positive_but_retains_old=int(sign>0 and a==0),nominates_later_negative=int(sign<0),nominates_later_negative_but_retains_old=int(sign<0 and a==0),nominates_later_tie=int(sign==0),nominee_confirmation_positive=int(q>0),positive_confirmation_keeps_old=int(q>0 and a==0),positive_confirmation_and_later_positive_but_keeps_old=int(q>0 and a==0 and sign>0))
    casekey=[r['root'],r['i'],r['k'],r['w'],r['h']]
    for g in range(4):
     k=(r['g'],j,b,*mt[j],int(h[g,j]));sig=int(np.sign(s[g]));info=dict(root=r['root'],source=r['i'],track=r['k'],w=r['w'],h=r['h'],block=g+1,dy=dy[g].tolist(),rules=mt,scope=int(h[g,j]),edge=d,goal=r['g'])
     if sig:
      connections[k][sig].append(info)
    hit=any(np.min(s[h[:,j]==v])<0<np.max(s[h[:,j]==v]) for v in set(h[:,j]))
    if hit:same.append(dict(case=casekey,scope=h[:,j].tolist(),signed_net=s.tolist(),measures=dy.tolist(),edge=d,rules=mt))
    if q>0 and a==0 and sign>0:
     ex.append(dict(case=casekey,scope_prior=r['ticket']['prior']['h'][j],uv_prior=r['ticket']['prior']['uv'],uv_after_probe=r['pros']['active']['after']['uv'],uv_after_check=r['locks']['active']['final']['uv'],q=int(d),nom=p,check_delta=DECODE[chk].tolist(),net_sums=net.tolist(),original_vs_nominee=c[:,p-1].sum(0).tolist()))
    rr.append(casekey)
 ks=[k for k,v in connections.items() if v[1] and v[-1]];num=sum(len(connections[k][s]) for k in ks for s in [-1,1]);example=None
 if ks:
  k=min(ks);example=[connections[k][1][0],connections[k][-1][0]]
 wr(HOME/'scope_to_choice.json',dict(post_hoc=True,cases=len(rr),choice=cv,opposite_sign_same_case_scope_cases=len(same),same_case_example=min(same,key=lambda x:x['case']) if same else None,matched_action_scope_keys_with_both_signs=len(ks),positive_negative_blocks_there=num,cross_case_example=example,positive_check_kept_original_example=min(ex,key=lambda x:x['case']) if ex else None,restriction='32 checks are finite, not oracle truth. Unsigned scope is the question selector target, not the only input to the separate decision head.'))
if __name__=='__main__':main()

