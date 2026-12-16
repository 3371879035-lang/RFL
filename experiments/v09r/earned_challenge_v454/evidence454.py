"""Reconstruct action changes, real costs and consequences from the saved interaction (no new rollouts)."""
from model454 import *
import json,gzip,sys
from types import SimpleNamespace
def shard(d,i):
    with np.load(d/f'data_{i}.npz',allow_pickle=False) as z:arr={k:z[k] for k in z}
    A=Counter();stories=[];Ix=0;phase=-1
    with gzip.open(d/f'raw_{i}.jsonl.gz','rt',encoding='utf8') as f:
        for line in f:
            k,z=json.loads(line)
            if k=='source' and isinstance(z,dict) and 'original' in z:src=z
            if k=='case':key=z;phase=-1
            if k=='plan454':
                H=z;F=H['F'];b=H['base'];o=H['ordinary'];ids=np.array(H['ids']);ix={int(a):j for j,a in enumerate(ids)};ps=dict(zip(ids,H['rules']));E=SimpleNamespace(ps=ps,carry=ps[F]);phase=0
                assert key[:2]==[src['root'],src['k']] and H['spent']<=42;sg=[];fc=[];dy=[];old=None
                uv=np.flatnonzero((ids>=16)&(np.array(H['raw'])<0));assert H['under_n']==len(uv)
                if len(uv):
                    assert H['under'][0]==ids[uv[np.argmax(np.array(H['order'])[uv])]] and H['under'][1]==ids[uv[np.argmax(np.array(H['raw'])[uv])]] and H['under'][2] in ids[uv]
            if phase<0:continue
            if k=='scout' and z[0]==101:
                assert phase==0;ref,rec=w.unpack(z[1]);fees={a:p.price(ref,rec,F,a) for a in rec}
                obs=lambda a,q:5*local(E,a,rec[F],rec[q])+p.dy(ref,rec,src['g'],F,q)+2
                def route(t,a,unread=False):
                    if not t:return [-1,a]
                    q=a if t==1 else o;s=NO if unread else obs(a,q)
                    return [q,H['tables'][t-1][ix[a]][s]]
                t,a=H['self'];u,oa=H['practice'];a0=H['forced'];q=H['q453'];want=[route(t,a),route(u,oa),route(2 if t else 0,a),route(t,a,True),[-1,H['direct']],route(1,a0),route(1,a0,True)]
                leg=[q,H['planned453'][5*w.visible(rec[F],rec[q])+p.dy(ref,rec,src['g'],F,q)+2]] if q>=0 else [-1,b]
                want.append(leg);ob=obs(a,a) if t else -1;of=obs(a0,a0);phase=1
            if k=='nominated454':
                assert phase==1 and z[:8]==want and z[9:]==[[-1,j] for j in [b,*H['under']]] and z[8][0]==H['q451'];chosen=z;phase=2
            if k=='verify':
                assert phase==2 and z[0]==130+len(sg);rf,rr=w.unpack(z[1]);sg.append([p.dy(rf,rr,src['g'],F,j) for _,j in chosen]);fc.append([p.price(rf,rr,F,j) if j!=F else 0 for _,j in chosen])
            if k=='seal451':old=z[1]
            if k=='sealed454':
                assert phase==2 and len(sg)==4 and old is not None
                plan=np.array(chosen);s=np.sum(sg,axis=0);c=np.sum(fc,axis=0);bill=np.array([H['spent']+(fees[q] if q>=0 else 0) for q,j in chosen])
                new=np.column_stack([plan,np.where(s>0,plan[:,1],F),bill,bill+c,s]);new[8]=[H['q451'],old[0],old[1],old[3],old[2],old[5]]
                assert np.array_equal(new,z) and np.array_equal(new,arr['policy'][Ix]);phase=3
            if k=='future':
                assert phase==3 and z[0]==270+len(dy);rf,rr=w.unpack(z[1])
                dy.append({j:p.dy(rf,rr,src['g'],F,j) for j in rr})
            if k=='end':
                assert phase==3 and len(dy)==32 and z==key and key==[int(arr['root'][Ix]),str(arr['k'][Ix]),*map(int,arr['loc'][Ix])] and ob==arr['self_obs'][Ix] and of==arr['obs'][Ix]
                y=np.array([[r[a] for r in dy] for a in new[:,2]]);yr=np.array([[r[a] for r in dy] for a in new[:,1]])
                assert np.array_equal(y,arr['Y'][Ix]) and np.array_equal(yr,arr['rawY'][Ix])
                A['cases']+=1;A['whole_nominations']+=len(new);A['post_observations_times_policies']+=y.size
                j=0 if new[0,1]!=new[3,1] else 5 if new[5,1]!=new[6,1] else None
                if j is not None:
                    jj=3 if j==0 else 6;oid=ob if j==0 else of;q=new[j,0];a=H['self'][1] if j==0 else H['forced']
                    stories.append(dict(key=key,voluntary=j==0,trial=int(q),carried=F,local_code=int(oid//5),external=int(oid%5-2),rules=ps[a],
                          prior=float(H['raw'][ix[a]]),read_vs_unread=[new[j].tolist(),new[jj].tolist()],future_signed_sums=[int(y[j].sum()),int(y[jj].sum())]))
                Ix+=1;phase=-1
    assert Ix==(len(arr.get('F',[])));return A,stories
def run(o):
    from concurrent.futures import ProcessPoolExecutor
    paths=[(d,i) for d in sorted(o.glob('field_[0-9][0-9][0-9]')) for i in range(len(list(d.glob('data_*.npz'))))]
    if not paths:paths=[(o,0)]
    total=Counter();stories=[]
    with ProcessPoolExecutor(min(4,len(paths))) as ex:
        for counts,rows in ex.map(job,paths):total.update(counts);stories.extend(rows)
    out=dict(receipt_readback=dict(total),examples=stories)
    (o/'receipt_readback.json').write_text(p.enc(out),encoding='utf8');print(dict(total),'changed-nomination records',len(stories))
def job(task):return shard(*task)
if __name__=='__main__':run(Path(sys.argv[1]))
