"""Independent readout of the objective at the stored refits and of the classifier from public input."""
from base364 import *
from material364 import rd
from analyze363 import weights,affine,gate,close
from scipy.special import expit
def check_catalog(st):
    wave=st['wave'];old=[];types={}
    def put(s,k):
        t=tuple(s);types[t]=types.get(t,0)|k
    for j in range(len(wave)):put([j],1)
    for w in sorted(set(wave)):
        ix=np.where(wave==w)[0]
        for a,b in zip(ix[::2],ix[1::2]):put((a,b),2)
    for w in sorted(set(wave)):put(np.flatnonzero(wave==w),4)
    assert list(types)==[tuple(np.flatnonzero(x)) for x in st['mask']] and list(types.values())==st['kind'].tolist()
    h,l,y=st['h'],st['l'],st['y'];one=np.eye(3)[y+1]
    for mask,W in zip(st['mask'],st['Ws']):
        z=~mask;gr=h[z].T@(soft(l[z]+h[z]@W)-one[z])+C['online_ridge']*W
        assert abs(gr).max()<1e-4+3e-7*z.sum()
    assert np.array_equal(st['Ws']@V,st['vec'])
def scores(st,h,m0,x,ns):
    mg=m0+h@(st['W']@V);g=mg>0
    ms=(h@st['vec'].T)+m0[:,None];candidate=ms>0;fl=candidate!=g[:,None]
    effects=np.tanh((ms-mg[:,None])*(1-2*g.astype(int))[:,None])
    scalar=np.c_[x,np.tanh(m0/3),np.tanh(mg/3),np.where(g,1,-1),np.full(len(x),np.log1p(len(st['y']))/5)]
    geom=[]
    for typ in (1,2,4):
        v=(st['kind']&typ)!=0
        if v.any():
            a=effects[:,v];geom.extend((fl[:,v].mean(1),a.mean(1),abs(a).mean(1),a.max(1),a.min(1),a.std(1)))
        else:geom.extend([np.zeros(len(x))]*6)
    rc=st['x'];y=st['y'];sw=np.arange(len(y))
    for c in sorted(set(y)):
        a=np.where(y==c)[0];sw[a]=np.r_[a[-1:],a[:-1]]
    inputs={}
    for nm in ('F','S'):
        hist=rc if nm=='F' else rc[sw];ws=[]
        for typ in (1,6):
            # Union by member, not one copy per counterfactual explanation.
            use=(st['kind']&typ)!=0
            mt=(fl[:,use].astype('d')@st['mask'][use])>0
            avg=mt/np.maximum(1,mt.sum(1))[:,None];ww=avg@hist
            ws.extend((ww,ww*x,avg@np.eye(3)[y+1],mt.any(1)[:,None]))
        inputs[nm]=np.column_stack((scalar,*geom,*ws)).astype('f').astype('d')
    qs={}
    for k in ('R','A','F','S'):
        a=inputs['S' if k=='S' else 'F'].copy()
        if k=='R':a[:,41:]=0
        if k=='A':a[:,59:]=0
        s=ns['F' if k=='S' else k];a=affine(a,s,'layers.0');a=affine(a*expit(a),s,'layers.2');p0=soft(affine(a*expit(a),s,'layers.4'))
        qs[k]=p0[:,2]-p0[:,0]
    return mg,candidate,fl,qs
def oldscore(st,h,m,x,n):
    hh,y,ll=st['h'],st['y'],st['l'];q=soft(ll+hh@st['W']);ev=np.column_stack((np.eye(3)[y+1],soft(ll),q))
    coeff=(y-q@V)/C['online_ridge'];d=(h@hh.T)*coeff
    return m+h@(st['W']@V)+((2*expit(gate(n,'J',x,st['x'],ev,m,d))-1)*d).sum(1)
def choices(v,st,typ):
    options=[(-int(s),int(st['mask'][j].sum()),j) for j,s in enumerate(v) if (typ==0 or st['kind'][j]&typ)]
    return int(min([(0,0,-1),*options])[2])
