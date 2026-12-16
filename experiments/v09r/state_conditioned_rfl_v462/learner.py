"""Public-only decision code. No world, ROOT, encounter identity, grader or RNG imports."""
import numpy as np
FEE=.012
DEFER=.080
def arr(x):return np.asarray(x,dtype=float)
def prior(model):return arr(model['prior']).copy()
def loss(model):
    # Mean cost of choosing the loser, estimated on the independent training grade tapes.
    return arr([[0,.0,model['severity'][2]],[DEFER,0,DEFER],[model['severity'][0],.0,0]])
def legal(old,withdraw):
    return [a for a in (0,1,2) if not withdraw or a!=old]
def action(p,model,old=None,withdraw=False):
    acts=legal(old,withdraw);risk=loss(model)@p
    return min(acts,key=lambda a:(risk[a],a!=1,a))
def update(p,lk,q,z):
    w=p*lk[q,:,z];return w/w.sum()
def question(p,model,qs=(0,1),old=None,wd=False):
    lk=arr(model['lk']);L=loss(model)
    stop=float((L@p)[action(p,model,old,wd)]);net=[]
    for q in qs:
        joint=p[:,None]*lk[q];r=L@joint
        mask=np.full(r.shape,False)
        if old is not None:
            withdr=np.full(36,True) if wd else joint[old] < .5*joint.sum(0)
            mask[old]=withdr
        r[mask]=np.inf;net.append(float(stop-np.min(r,axis=0).sum()-FEE))
    j=int(np.argmax(net));return (qs[j] if net[j]>0 else None),net
def scope(frame):return [frame[1],frame[3]]  # public intake and first workload
def memorize(p,rule,frame,a,read_count):
    if a==1 or not read_count or p[a]<.5:return None
    # Only rule, public applicability and two log odds vs equivalence. No history or ID.
    return dict(rule=list(rule),scope=scope(frame),log_odds=[float(np.log(p[0]/p[1])),float(np.log(p[2]/p[1]))])
def enter(model,frame,memory):
    if memory is None or memory['scope']!=scope(frame) or memory['rule']!=list(model['rule']):return prior(model),None
    v=np.exp([memory['log_odds'][0],0,memory['log_odds'][1]]);v/=v.sum()
    i=int(np.argmax(v));assert i!=1
    # Bound every pair of hypothesis odds, preserve decisive sign of the memory.
    top=min(.6,v[i]);j,k=[h for h in range(3) if h!=i];a=1-top
    # Both non-leading entries must be in [top/3,top] and sum to 1-top.
    u=np.clip(a*v[j]/(v[j]+v[k]),max(top/3,a-top),min(top,a-top/3))
    p=np.zeros(3);p[i]=top;p[j]=u;p[k]=a-u
    assert p.max()/p.min()<=3.000000001 and p[i]>=.5-1.e-10
    return p,i
def receive(p,q,z,model,old,wd):
    post=update(p,arr(model['lk']),q,z)
    return post,bool(wd or (old is not None and post[old]<.5))

