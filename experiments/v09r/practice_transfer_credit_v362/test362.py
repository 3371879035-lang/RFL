import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'src'))
from rfl_practice_transfer_credit_v362 import *
class Tests(unittest.TestCase):
    def test_margin_derivative_is_stationarity_derivative(self):
        rng=np.random.default_rng(342);h=rng.normal(size=(7,3));l=rng.normal(size=(7,3));W=rng.normal(size=(3,3))
        H=hessian(h,l,W,2.);test=rng.normal(size=(3,3));e=1e-5
        def grad(w):return 2*w+h.T@probs(l+h@w)
        np.testing.assert_allclose(H@test.ravel(),((grad(W+e*test)-grad(W-e*test))/(2*e)).ravel(),rtol=1e-7)
        p=probs(l[:2]+h[:2]@W);v=margin_sens(h[:2],p,H,h[2:5])
        for j in range(2):
            for c in range(3):
                dw=np.linalg.solve(H,np.outer(h[j],np.eye(3)[c]-p[j]).ravel()).reshape(W.shape)
                np.testing.assert_allclose(v[:,j,c],h[2:5]@dw@V)
    def test_signed_future_credit_and_zero_difference(self):
        h=np.eye(2);l=np.array([-.1,.1]);y=np.array([1,-1]);w=np.zeros((2,3));new=w.copy();new[:,2]=[.2,-.2]
        c=branch_credit(h,l,y,w,[w,new]);self.assertEqual(c.tolist(),[[0,0,0,0],[2,2,0,2]])
    def test_realized_outcome_not_in_rank_features(self):
        h=np.ones((2,33));z=np.zeros((2,79));l=np.zeros((2,3));w=np.zeros((33,3))
        f=features(z,h,l,np.ones(2,bool),w,empty_history(),2)
        self.assertTrue(np.isfinite(f).all());np.testing.assert_array_equal(f[0],f[1])
if __name__=='__main__':unittest.main()
