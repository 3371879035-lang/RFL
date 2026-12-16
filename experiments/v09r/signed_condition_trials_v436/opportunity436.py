from task436 import HOME,rd,wr,enc,np,gzip,json,Counter,V,D
from collections import defaultdict
def main():
 o=HOME/'field';counts=Counter();tab=defaultdict(Counter);examples={}
 for w in rd(o/'audit.json')['workers']:
  with gzip.open(o/f"verified_{w['i']}.json.gz",'rb') as fp:
   for r in json.load(fp):
    d=r['d'];s=np.array(r['HS'],'f2');zz=np.array(r['Z']);eff=V[zz//12];both=(eff.max(0)>0)&(eff.min(0)<0);counts.update(cases=1,any_edge_both=int(both.any()),chosen_both=int(both[d]),other_only=int(both.any() and not both[d]))
    groups=defaultdict(list)
    for i,v in enumerate(eff[:,d]):
     if v:groups[s[i].tobytes()].append((i,int(v)))
    collided=False
    for key,items in groups.items():
     vals=[v for i,v in items]
     if min(vals)<0<max(vals):
      collided=True;p=next(i for i,v in items if v>0);q=next(i for i,v in items if v<0);counts['ambiguous_signature_groups']+=1;counts['minimum_observed_sign_errors_for_exact_deterministic_local_rule']+=min(sum(v>0 for v in vals),sum(v<0 for v in vals))
      ex=dict(root=r['root'],source=r['source'],edge=d,rule=r['rules'][d//2],public=s[p].astype('f8').tolist(),tapes=[40+p,40+q],effects=[D[zz[p,d]//12].tolist(),D[zz[q,d]//12].tolist()])
      if 'identical_state' not in examples or ex['root']<examples['identical_state']['root']:examples['identical_state']=ex
    counts['chosen_both_with_exact_state_conflict']+=int(collided)
    counts['chosen_all_net_zero']+=int(not np.any(eff[:,d]));v=r['pros']['active']['v'];c=np.array(r['C']);sg=int(np.sign(V[c[:,v-1]].sum()));ca=r['locks']['active']['act'];ty=r['locks']['type_only']['act'];rc=int(np.sign(V[r['check'][str(v)]]))
    key='good' if sg>0 else 'bad' if sg<0 else 'tie';u=tab[key];u.update(n=1,both_take=int(bool(ca and ty)),both_skip=int(not ca and not ty),only_local_takes=int(bool(ca and not ty)),only_type_takes=int(bool(ty and not ca)),positive_check=int(rc>0),positive_check_active_takes=int(rc>0 and ca>0),positive_check_type_takes=int(rc>0 and ty>0))
 wr(HOME/'opportunity.json',dict(field=counts,local_update=tab,examples=examples,scope='held after all locks, only a within-observed-signature conflict not automatic evidence of unlearnability'))
if __name__=='__main__':main()

