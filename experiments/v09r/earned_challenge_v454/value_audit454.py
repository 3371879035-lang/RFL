"""Read the question prices the trained selector actually predicted BEFORE seeing the answer."""
from report454 import *
import gzip,json
def evalprices(o):
    rows=[]
    for d in sorted(o.glob('field_[0-9][0-9][0-9]')):
        for i in range(len(list(d.glob('data_*.npz')))):
            f=np.load(d/f'data_{i}.npz',allow_pickle=False)
            if not f.files:continue
            n=0
            with gzip.open(d/f'raw_{i}.jsonl.gz','rt',encoding='utf8') as log:
                for line in log:
                    k,z=json.loads(line)
                    if k!='plan454':continue
                    assert np.array_equal(z['self'],[f['self_type'][n],f['self_a'][n]])
                    pos={a:j for j,a in enumerate(z['ids'])};v=np.array(z['values'])
                    for ai,route in [(0,z['self']),(1,z['practice']),(4,[0,z['direct']]),(5,[1,z['forced']])]:
                        t,a=route;est=v[pos[a],t]
                        jj=f['policy'][n,:,4];yy=f['Y'][n].mean(-1)*(1-jj/BUD)
                        rows.append([f['root'][n],ai,t,est,yy[ai]-yy[9]])
                    n+=1
            assert n==len(f['root']);f.close()
    rows=np.array(rows);res={}
    for ai in (0,1,4,5):
        for ty in (-1,0,1,2):
            z=rows[(rows[:,1]==ai)&((rows[:,2]==ty)|(ty==-1))]
            if not len(z):continue
            r=z[:,0];res[ARMS[ai]+':'+str(ty)]=dict(cases=len(z),roots=len(np.unique(r)),predicted_increment_J1000=float(roots(z[:,3],r).mean()*1000),
                realized_increment_J1000=interval(z[:,4]*1000,r),prediction_minus_actual_J1000=interval((z[:,3]-z[:,4])*1000,r))
    # Conditional on originally chosen queries; process dependence at a fixed external change is a property of a precommitted table, not proof of causality.
    (o/'selection_value.json').write_text(p.enc(res),encoding='utf8');print(p.enc(res))
if __name__=='__main__':evalprices(Path(sys.argv[1]))
