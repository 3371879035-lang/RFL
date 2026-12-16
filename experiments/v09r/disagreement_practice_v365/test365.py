from base365 import *
def main():
    # Same policy copied many times must not create several votes; HT over a slate still estimates its actual total.
    a=np.array([[0,1,0],[0,0,1],[1,1,1],[0,0,1]],bool);rep=representatives(a);u=np.array([1,-1,0,1])
    for method in METHODS:
        q=probabilities(method,a,rep,np.array([0.,3.,-1.]),2,1.)
        ds=a.astype(int)-a[:,:1];assert abs(q.sum()-1)<1e-12 and np.all(q[np.any(ds!=0,axis=1)]>0)
        out=np.zeros(3)
        for j in np.flatnonzero(q):
            sc=np.zeros(3);update(sc,a[j],u[j],q[j]);out+=q[j]*sc
        np.testing.assert_allclose(out,ds.T@u,atol=1e-12)
        aa=a[:,[0,1,2,2,2]]
        np.testing.assert_allclose(q,probabilities(method,aa,representatives(aa),np.array([0.,3.,-1.,-1.,-1.]),2,1.))
    before=probabilities('active',a,rep,np.zeros(3),0,1.)
    sc=np.zeros(3);update(sc,a[0],1,before[0]);after=probabilities('active',a,rep,sc,1,1.)
    assert not np.allclose(before,after) and whole(sc,[0,1,1])==1
    assert whole(np.array([0.,0.,0.]),[0,2,1])==0 and whole(np.array([0.,1.,1.]),[0,2,1])==2
    for eligible,m in [(np.ones(4,bool),a),(np.array([1,1,0,1],bool),a)]:
        ix=slates(eligible,m,2,np.random.default_rng(2));assert sorted(np.concatenate(ix))==np.flatnonzero(eligible).tolist()
    print('PASS: active response, clone neutrality, support, exact slate expectation, tie and budget-independent slate partition')
if __name__=='__main__':main()
