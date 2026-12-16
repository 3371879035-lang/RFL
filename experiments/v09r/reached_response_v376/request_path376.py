"""Did a changed submitted command actually move the actuator at t=2, only later, or never? Frozen traces only."""
from read376 import *
def main():
    by=defaultdict(Counter);ex=[]
    for i in C['sources']:
        for j in range(C['blind_panels']):
            dd=R/str(i)/f'{j:02}_blind';p=nz(dd/'before.npz');a=nz(dd/'early_seal.npz');l=nz(dd/'reached_action_seal.npz');raw=nz(dd/'raw.npz');rt=p['root'];g=p['goal'];ix=np.arange(len(rt));mp={int(r):j for j,r in enumerate(rt)};tr={}
            with gzip.open(dd/'routes.jsonl.gz','rt',encoding='utf8') as f:
                for line in f:
                    v=json.loads(line)
                    if v['ev']=='late_path':tr[mp[v['root']],v['early'],v['late']]=v['tr']
            for k in K:
                t=k+'_';e=a[t+'early'].astype(int);z=raw[t+'z'];keep=z[:,0];pp=l[t+'public_t2']
                for arm,ref in [('post','keep'),('post','pre'),('post','masked'),('pre','keep')]:
                    xa=l[t+arm];xb=l[t+ref];oa=z[ix,xa];ob=z[ix,xb];d=yval(keep,oa,g)-yval(keep,ob,g)
                    for m in np.flatnonzero(xa!=xb):
                        ca=0 if xa[m]==pp[m,9]+1 else xa[m];cb=0 if xb[m]==pp[m,9]+1 else xb[m];one=tr[m,e[m],ca];two=tr[m,e[m],cb]
                        first=next((h for h,(a1,b1) in enumerate(zip(one,two)) if a1[2]!=b1[2]),None)
                        if first is None:assert one==two and oa[m]==ob[m]
                        else:assert first>=2 and one[:first]==two[:first]
                        if first is None:label='never'
                        elif first==2:label='immediate'
                        else:label='later'
                        by[f'{k}/{arm}-{ref}/{label}'].update(commands=1,outcome_changed=int(oa[m]!=ob[m]),better=int(d[m]>0),worse=int(d[m]<0),net=int(d[m]))
                        if arm=='post' and ref=='masked' and d[m]!=0 and not any(z['i']==i and z['k']==k and z['sign']==int(np.sign(d[m])) and z['path']==label for z in ex):
                            ex.append(dict(i=i,k=k,path=label,sign=int(np.sign(d[m])),first_step=first,root=int(rt[m]),committed_early=int(e[m]),late_commands=[int(xb[m]),int(xa[m])],late_executions=[two[2][2],one[2][2]],terminals=[int(ob[m]),int(oa[m])],goal=int(g[m])))
    save(R/'report/request_paths.json',dict(note='A submitted mode enters a stateful controller. Credit is for the command and its full continuation; equal immediate actuations alone do not prove equal interventions.',counts=by,examples=ex))
if __name__=='__main__':main()
