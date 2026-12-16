from field459 import *
def run(out):
    dd=HERE/'wiring459_native';(dd/'world').mkdir(parents=True)
    W.BASES['separate459_field']=890*10**12
    ns=load(out/'ck'/'start.pt');al=old.load(ALLOC);ct=Counter();events=Counter()
    with gzip.open(dd/'raw.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
        def log(tag,x):events[tag]+=1;f.write(p.enc([tag,x])+'\n')
        gen=old.catalogs(0,0,'separate459_field',dd,16,float('inf'),log,ct)
        rows=[]
        for ori,alt,B in gen:
            for A in (ori,alt):rows.append(case(ori,A,B,[ns,ns],al,log))
            break
    assert len(rows)==2 and events['purchase_decisions']==events['nominated_before_any_confirmation']==events['deployed_before_followup']==2
    for r in rows:
        assert (r['act'][...,9]<=504).all() and (r['ref'][...,9]<=504).all()
        assert all(np.array_equal(r['act'][:,:,:,0,:2],r['act'][:,:,:,k,:2]) for k in (1,2))
    p.wr(dd/'wiring.json',dict(rows=len(rows),events=dict(events),same_initial_visibility=[int(r['same_initial_obs']) for r in rows],role='wiring only, pre-training initialization, disjoint namespace'))
if __name__=='__main__':
    torch.set_num_threads(1);run(Path(sys.argv[1]).resolve())
