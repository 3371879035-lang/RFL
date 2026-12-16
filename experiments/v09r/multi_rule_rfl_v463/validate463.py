from arena463 import *
from brain463 import Brain,norm
def wiring(B):
    from trial463 import Actor,physical
    rows=[]
    for r in roots('wire'):
        z=schedule(r,'pair')[0];base=oracle(r,'1',z);records=[]
        for i,k in enumerate(B.rules[1:],1):
            tracks=[]
            for t in range(8):
                s=spec(r,'1',t,z);a=w.rr(s,r,k,True);assert a==w.rr(s,r,k)
                src,j,l,h,d=k;assert a['submitted']==[d if rq==src and l<=x[j]<=h else rq for rq,x in zip(a['request'],a['state'])]
                tracks.append(a)
            records.append(dict(i=i,hits=[len(v['hits']) for v in tracks],first=tracks[0]))
        x=context(obs(r,'1',z,True,True));a=Actor(B,x,None);sealed=Actor(B,x,None)
        assert dig(a.entry)==dig(sealed.entry)
        # Instrument the IO gate even if the autonomous actor declines this wiring-only question.
        q=a.pl['questions'][0];rc=physical((r,'1'),z,0,q,B);a.accept(q,rc['symbol'])
        assert not sealed.hist and sealed.decision()==sealed.pl['pre'] and np.array_equal(sealed.b,B.enter(x)[0])
        # Scalar Bellman tree, independent of the vectorized pair-moment expression.
        p=sealed.b;v0=max(p@B.U);net=[]
        for i in range(len(B.q)):
            nxt=np.zeros(len(B.q))
            for h in range(9):
                jnt=p*B.P[:,i,h];mass=jnt.sum();post=jnt/mass;stop=max(post@B.U)
                for j in range(len(B.q)):
                    joint=(post[:,None]*B.P[:,j]).T@B.U
                    nxt[j]+=mass*max(stop,joint.max(1).sum()-.012)
            net.append(nxt-.012-v0)
        err=abs(np.max(net)-a.pl['net']);assert err<1e-10
        rows.append(dict(root=r,base=base,checked=records,io_question=q,io_symbol=rc['symbol'],sealed_seen=[],scalar_DP_error=err))
    assert all(any(max(row['checked'][i]['hits'])>=2 for row in rows) for i in range(len(B.rules)-1))
    put('wire_traces.json',rows)
def calibration(B):
    U=B.U;centers=np.stack([(U-U[:,:1])[B.z==j].mean(0) for j in range(6)])
    pairs=[];trans=[];rootset=roots('cal');reps=np.zeros(len(B.rules),int);episodes=0
    for root in rootset:
        def score(e,z,start,n,count=False):
            nonlocal episodes
            uu=[]
            for t in range(start,start+n):
                s=spec(root,e,t,z);rr=[w.rr(s,root,k) for k in B.rules]
                uu.append([w.value(a) for a in rr])
                if count:reps[:]+=np.array([len(v['hits'])>=2 for v in rr]);episodes+=1
            return np.mean(uu,0)
        ls=schedule(root,'pair');rank=np.argsort(-score('1',ls[0],3200,12),kind='stable')[:2]
        us=[];frames=[]
        for e,z in zip(('1','A','B'),ls):
            us.append(score(e,z,3500,32,True));frames.append(obs(root,e,z,False)['frame'])
        assert frames[0]==frames[1]==frames[2]
        pairs.append(dict(root=root,rank=rank,u=us))
        old=None
        for t,z in enumerate(schedule(root,'s')):
            e='calstream'+str(t);y=score(e,z,3900,20);cl=int(np.argmin(np.sum((centers-(y-y[0]))**2,1)))
            x=context(obs(root,e,z,False));b,_,_=B.enter(x);pi=b@B.I
            if old is not None:
                pred=B.enter(x,dict(scope=x[1:3],claim=None,type_posterior=np.eye(6)[old]))[0]@B.I
                selfrate=np.trace(rdN)/rdN.sum();diag=selfrate*np.eye(6)[old]+(1-selfrate)*pi
                trans.append([root,t,old,cl,*(float(-np.log(v[cl])) for v in (pred,pi,diag))])
            old=cl
    terms=np.array([[u[v['rank'][0]]-u[v['rank'][1]] for u in v['u']] for v in pairs]);sign=np.sign(terms)*(np.abs(terms)>1/16)
    sa=sign[:,0]*sign[:,1]==1;sb=sign[:,0]*sign[:,2]==-1
    put('calibration.json',dict(pairs=pairs,transitions=trans,mean_logloss_T_marginal_persistence=np.mean([v[-3:] for v in trans],0),
                                episodes=episodes,repeat_ge2=reps,keep=int(sa.sum()),reverse=int(sb.sum()),both=int((sa&sb).sum())))
def validate(B): 
    global rdN
    rdN=np.array(rd('model.json')['T_counts']);calibration(B)

