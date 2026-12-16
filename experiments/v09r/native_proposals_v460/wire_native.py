from native460 import *
def run():
    out=HERE/'wire_native';(out/'world').mkdir(parents=True);ct=Counter();raw=out/'source.jsonl.gz'
    with gzip.open(raw,'xt',encoding='utf8') as f:
        def note(k,x):f.write(p.enc([k,x])+'\n')
        a,c,b=next(legacy.catalogs(0,0,'wire460_train',out,20,float('inf'),note,ct))
        infos=[]
        for A in (a,c):
            u,B,n=spaces(a,A,b);old_equivalence(u,111);old_equivalence(B,111)
            new=next(o for o in u.pgs if len(o)==2 and o not in u.fixed);z,cost=u.pair(111,(),new)
            infos.append(dict(n=len(u.pgs),fixed=u.fixed,example_new=new,token=z,fee=cost,prefix=n))
    p.wr(out/'wire.json',dict(only='disjoint native wiring',records=infos))
if __name__=='__main__':torch.set_num_threads(1);run()
