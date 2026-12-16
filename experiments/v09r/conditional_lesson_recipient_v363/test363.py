"""Mathematical identities used by the conditional update, independent of the map's score."""
import unittest
from base363 import *
from rfl_conditional_lesson_recipient_v363 import prob
class Properties(unittest.TestCase):
    def test_joint_identity_not_sum_of_counterfactual_wins(self):
        setup_cpu();rng=np.random.default_rng(19);h=rng.normal(size=(17,33));h/=8;h[:,0]=1
        x=rng.normal(size=(17,37));l=rng.normal(size=(17,3));y=np.arange(17)%3-1;hr=rng.normal(size=(11,33))/8;hr[:,0]=1
        W,_=adapt(h,l,y,2);H=history(h,l,x,y,W,2);np.testing.assert_allclose(decomp(H,hr).sum(1),hr@(W@V),atol=2e-6)
        nets={k:ScopeGate() for k in ('C','D','J')};m=rng.normal(size=11)
        preds,_=predict(nets,H,hr,m,x[:11]);expected=m+hr@(W@V)
        for p in preds.values():np.testing.assert_array_equal(p,expected)
        # No acquired history must not silently let the learned network insert an answer.
        empty=history(h[:0],l[:0],x[:0],y[:0],np.zeros_like(W),2)
        for net in nets.values():
            with torch.no_grad():net.ticket[-1].bias.add_(1.5)
        pp,_=predict(nets,empty,hr,m,x[:11])
        for a in pp.values():np.testing.assert_array_equal(a,m)
    def test_order_invariance_and_exact_context_ablations(self):
        setup_cpu();torch.manual_seed(6);xr=torch.randn(4,37);xd=torch.randn(9,37);e=torch.randn(9,9);m=torch.randn(4);ds=torch.randn(4,9);mg=m+ds.sum(1)
        net=ScopeGate()
        with torch.no_grad():net.ticket[-1].weight.normal_(0,.3)
        perm=torch.arange(8,-1,-1)
        torch.testing.assert_close(joint(net,'J',xr,xd,e,m,mg,ds),joint(net,'J',xr,xd[perm],e[perm],m,mg,ds[:,perm]))
        torch.testing.assert_close(net(xr,xd,e,m,ds,'C'),net(xr,xd+3,e,m,ds,'C'))
        torch.testing.assert_close(net(xr,xd,e,m,ds,'D'),net(xr.flip([0]),xd,e,m,ds,'D'))
        yy=np.array([0,-1,0,1,1]);ix=rotate(yy);assert np.array_equal(yy[ix],yy) and sorted(ix.tolist())==list(range(len(yy)))
if __name__=='__main__':unittest.main()
