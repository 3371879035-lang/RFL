import numpy as np
from model390 import pick
def priorities(nat,alt,I,allow,inc,tie,neutral=False):
    # I maps each physically visited changed prefix back to its natural root.
    # For each hypothesis expert: symmetric split of the predicted utility change into a keep-distribution and a repair-conditional contribution.
    p0=nat['ps'][I];p1=alt['ps'];r0=nat['sr'][I];r1=alt['sr']
    b=np.einsum('neb,naeb->nae',p1-p0,(r1+r0)/2);z=np.einsum('neb,naeb->nae',(p1+p0)/2,r1-r0)
    assert np.allclose(b+z,alt['ve']-nat['ve'][I],atol=1e-9)
    w=(nat['wb'][I,None,:]+alt['wb'][:,None,:]+nat['wr'][I]+alt['wr'])/4
    if neutral:w=np.full_like(w,1/3)
    def var(v):
        mu=(w*v).sum(2);return (w*(v-mu[:,:,None])**2).sum(2)
    ds=np.linalg.norm(nat['emb'][I]-alt['emb'],axis=1)/np.sqrt(alt['emb'].shape[1]);sc=(var(b)+var(z)+.25*(var(nat['ve'][I])+var(alt['ve'])))/(1+ds[:,None])
    vote0=np.stack([pick(nat['ve'][I,:,e],allow) for e in range(3)],1);vote1=np.stack([pick(alt['ve'][:,:,e],allow) for e in range(3)],1)
    hit0=vote0[:,None,:]==np.arange(4)[None,:,None];hit1=vote1[:,None,:]==np.arange(4)[None,:,None]
    crossing=(hit0!=hit1).any(2);cited=hit0.any(2)|hit1.any(2);contested=cited&((~hit0).any(2)|(~hit1).any(2)|(inc[I,None]!=np.arange(4)[None,:]))
    return b,z,sc,ds,crossing,contested
def directed(order,cap,nrandom,rank,random_u,random_a):
    # Keep a random fraction of the fixed shortlist for situations not nominated by today's explanations.
    first=order[:nrandom];used=set(map(int,first));out=[(int(i),int(random_u[i]),int(random_a[i]),'random') for i in first]
    for v in rank:
        _,_,score,t,i,u,a=v;i=int(i)
        if len(out)>=cap:break
        if i not in used:out.append((i,int(u),int(a),'boundary'));used.add(i)
    for i in order:
        if len(out)>=cap:break
        if int(i) not in used:out.append((int(i),int(random_u[i]),int(random_a[i]),'unranked'));used.add(int(i))
    return out
