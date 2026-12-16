"""Induce a falsifiable preference reversal from the model's own program; learn a local edit only from tried alternatives."""
import numpy as np
from program391 import PRE_NAMES,RECEIPT_NAMES,names
def values(q):
    p=np.array(q['value']).reshape(5,4);return p[:,1]-p[:,2]-p[:,3]
def rules(md):
    nodes=md.resp.nodes;out={};nn=names(md.mode)
    for j,v in enumerate(nodes):
        if 'field' not in v or v['field']<len(PRE_NAMES):continue
        left,right=values(nodes[v['left']]),values(nodes[v['right']]);opts=[]
        for a in range(5):
            for b in range(5):
                dl=left[a]-left[b];dr=right[b]-right[a]
                if dl>0 and dr>0:opts.append((min(dl,dr),dl+dr,-a,-b,dl,dr))
        if not opts:continue
        floor,_,a,b,dl,dr=max(opts);out[j]=dict(node=j,field=v['field'],observable=nn[v['field']],kind='receipt' if v['field']<len(PRE_NAMES)+len(RECEIPT_NAMES) else 'sensor',cut=v['cut'],a=-a-1,b=-b-1,left_delta=float(dl),right_delta=float(dr),floor=float(floor),support=v['n'])
    return out
def walk(md,x):
    n=0;path={}
    while 'field' in md.resp.nodes[n]:
        q=md.resp.nodes[n];s=int(x[q['field']]>q['cut']);path[n]=s;n=q['right' if s else 'left']
    return path
def effective(r,nom):return nom if r<0 else r
def scope(path,orig,nom,rules,hist):
    opts=[]
    for v,s in path.items():
        if v not in rules:continue
        z=rules[v];a,b=z['a'],z['b']
        if orig not in (a,b) or effective(a,nom)==effective(b,nom):continue
        left=hist.get((v,0,orig),(0,0));right=hist.get((v,1,orig),(0,0));nn=left[0]+right[0]
        if nn:opts.append(((left,right)[s][0],nn,z['floor'],-v,s))
    return max(opts) if opts else None
def responses(path,orig,nom,rules,hist):
    chosen=scope(path,orig,nom,rules,hist)
    if chosen is None:return [orig]*4,-1,-1
    _,_,_,v,s=chosen;v=-v;z=rules[v];a,b=z['a'],z['b'];other=b if orig==a else a;d=hist.get((v,s,orig),(0,0))[1];w=sum(hist.get((v,h,orig),(0,0))[1] for h in (0,1))
    return [orig,other if d>0 else orig,other if w>0 else orig,(a,b)[s]],v,s
def learn(hist,v,side,orig,a,b,ya,yb):
    if orig not in (a,b):return
    n,d=hist.get((v,side,orig),(0,0));hist[v,side,orig]=(n+1,d+int(yb-ya if orig==a else ya-yb))
def export(hist):return [dict(node=v,side=s,incoming=a,n=n,delta=d) for (v,s,a),(n,d) in sorted(hist.items())]
def restore(rows):return {(z['node'],z['side'],z['incoming']):(z['n'],z['delta']) for z in rows}
