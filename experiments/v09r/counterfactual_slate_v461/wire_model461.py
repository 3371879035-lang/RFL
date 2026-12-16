from slate461 import *
if __name__=='__main__':
    torch.set_num_threads(1);d=ROOT461/'wire_model';(d/'world').mkdir(parents=True);ct=Counter();tbl=tabread()
    with gzip.open(d/'raw.gz','xt',encoding='utf8') as log:
        note=lambda k,x:log.write(p.enc([k,x])+'\n')
        a,alt,b=next(legacy.catalogs(0,0,'wire461_field',d,12,float('inf'),note,ct));ar,B,pr=spaces(a,a,b);net=loadck(str(WEIGHTS))[0]
        bg=max(0,float(net.predict(B,[B.fixed[1]])['v'][0]));md=MenuDesign(net,ar,tbl,BUD-pr,bg)
        oldidx,newidx,st=md.select();assert tuple(ar.pgs[i] for i in oldidx)==tuple(net.propose(ar)) and oldidx[0]==newidx[0]
        sl=[ar.pgs[i] for i in newidx];s=net.predict(ar,sl);q,j,buy,v,dry=policy(s,BUD-pr,bg);c=statement(s,q,BUD-pr,bg,tbl);assert all(np.allclose(k.sum(1),1) for k in c['hz'].values())
        note('wire_prediction_before_purchase',publish(c));sy,fee=ar.pair(111,(),sl[q-1])
        assert c['tab'][fee,sy]==nominate(s,[(q,sy)],BUD-pr-fee,bg) and c['seal'][fee]==nominate(s,[],BUD-pr-fee,bg)
        p.wr(d/'result.json',dict(old=oldidx,new=newidx,stages=st,question=q,true_token=sy,fee=fee,checks='prediction locked before true trial; same lead and old top3 exact',root=a.c.root))
