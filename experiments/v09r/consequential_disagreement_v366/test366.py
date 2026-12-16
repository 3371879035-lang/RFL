from common366 import *
def main():
    a=np.array([[0,0,1,1],[0,0,1,1],[1,1,1,1],[0,1,1,0]],bool)
    u=np.array([1,-1,1,0]);m=np.array([.85,.1,.3,.6]);mu=np.array([-.38,.31,.9,.11]);rep=representatives(a)
    for key in METHOD:
        q=ask(key,a,rep,np.array([0.,2.,-.3,1.]),m,2,1.);assert abs(q.sum()-1)<1e-9
        v=np.zeros(4);w=v.copy()
        for j in np.flatnonzero(q):
            real,corrected,_=account(a,mu,j,u[j],q[j]);v+=q[j]*real;w+=q[j]*corrected
        np.testing.assert_allclose(v,(a.astype(int)-a[:,:1]).T@u,atol=1e-12);np.testing.assert_allclose(v,w,atol=1e-12)
    model=Consequence();m0,ms=model.forecast(np.zeros((3,36),'f'));assert np.all(abs(ms)<=m0)
    learn=ask('consequence',a,rep,np.zeros(4),m,0,1.,0.);sham=ask('misbound',a,rep,np.zeros(4),m,0,1.,0.)
    assert np.isclose(learn[0]/learn[1],m[0]/m[1]) and not np.allclose(learn,sham)
    print('PASS conditional outcome head, signed residual and measured HT expectation, conditional binding and positive support')
if __name__=='__main__':main()
