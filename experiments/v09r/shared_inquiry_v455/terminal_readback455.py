from report455 import *
from world455 import gzip
def run(out,main):
    formal=read(main,'field')['roots'];train=read(main,'train')['roots'];allroots=[];num=0;total=0;cost=np.zeros(2,'i8');examples=[]
    for d in sorted(out.glob('w[0-9][0-9][0-9]')):
        for rec in p.rd(d/'manifest.json')['shards']:
            i=rec['i'];f=d/rec['file'];archive=d/f'raw_{i}.jsonl.gz';assert p.dig(f)==rec['data'] and p.dig(archive)==rec['raw']
            with np.load(f) as data:
                if not data.files:continue
                allroots.extend(data['roots'].ravel());pos=0;goals={};ctx={}
                with gzip.open(archive,'rt',encoding='utf8') as r:
                    for line in r:
                        k,z=json.loads(line)
                        if k=='source' and isinstance(z,dict) and 'original' in z:goals[z['root']]=z['g']
                        if k=='dossier':ctx[z['root']]=z
                        if k=='stream':idx,rs,order=z;memo={};alt=None;assert idx==pos
                        if k=='alternative_before_results':alt=z
                        if k=='physical':
                            rt,t,a,pack=z;f0,rr=w.unpack(pack);F=ctx[rt]['F'];memo[rt,t,a]=(p.dy(f0,rr,goals[rt],F,a),p.price(f0,rr,F,a))
                        if k=='alternative_sealed':
                            rt,aa,gg,ff,F=z;assert alt and rt==rs[order[-1]];expected=[ctx[rt]['ids'][alt[1]],ctx[rt]['ids'][0]];assert aa==expected
                            for b,a in enumerate(aa):
                                tr=[memo[rt,150+j,a] for j in range(4)];assert [sum(v[0] for v in tr),sum(v[1] for v in tr)]==[gg[b],ff[b]]
                                assert ff[b]<=alt[2] and data['sum4'][pos,b]==gg[b] and data['fee'][pos,b]==ff[b]
                        if k=='end_stream':
                            total+=1;assert data['eligible'][pos]==(alt is not None)
                            if alt:
                                num+=1;cost+=data['fee'][pos]
                                for b,a in enumerate(aa):assert np.array_equal(data['rawy'][pos,b],[memo[rt,320+j,a][0] for j in range(32)])
                                if gg[0]>0:examples.append(dict(root=rt,slot=alt[0],remaining=alt[2],predicted_advantage=alt[3][alt[1]],actual_steps=ff[0],test_sum=gg[0],future_mean=float(data['rawy'][pos,0].mean()),future_sign=signs(data['rawy'][pos,0])))
                            pos+=1
                assert pos==len(data['roots'])
    assert not np.intersect1d(allroots,formal).size and not np.intersect1d(allroots,train).size and len(set(allroots))==3*total
    obj=dict(streams=total,roots=len(allroots),qualifying=num,extra_steps=list(map(int,cost)),all_adoptions_highest=examples)
    (out/'readback.json').write_text(p.enc(obj),encoding='utf8');print(p.enc(obj))
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
