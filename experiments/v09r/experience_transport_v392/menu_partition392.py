"""The held result prompted this structural readback, not a further fit. Each prediction expert can vary its action inside a late region; a single literal cannot."""
from common392 import *
from practice392 import policy_load
def main():
 s=defaultdict(Counter);per={}
 for i in range(8):
  m=policy_load(E/'menu1'/str(i)/'menus_before_trial.pt')
  for k in K:
   orig=m[k+'/old']['late'];ex=m[k+'/expanded']['late'];z=Counter()
   for old,node in zip(orig,ex):
    if 'field'in node:continue
    v=np.asarray(node['value']);v0=v[:4];a=v0.max();b=v[4:].max();assert np.array_equal(old['value'],v0) or np.allclose(old['value'],v0,atol=1e-13,rtol=0);tag='literal_strictly_higher' if b>a else 'literal_equal' if b==a else 'literal_lower';z['leaves']+=1;z['n']+=node['n'];z[tag+'_leaves']+=1;z[tag+'_examples']+=node['n']
   s[k].update(z);per[k+'/'+str(i)]=z
 put(E/'menu1/region_readback.json',dict(per=per,total=s,meaning='rows are old root-disjoint late-jury branch observations; not held opportunities, not independent seeds. expanded favors old proposals on exact ties. Strict literal lead permits a novel request but does not imply it in every case.'))
if __name__=='__main__':main()
