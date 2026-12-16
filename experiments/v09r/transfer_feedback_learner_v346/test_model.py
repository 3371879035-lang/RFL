from pathlib import Path
import sys,unittest,copy
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'src'))
from rfl_transfer_feedback_learner_v346 import Credit,values,predict,plan_prob,outcome,panel
from rfl_future_practice_value_v345 import Student

class Checks(unittest.TestCase):
    def test_exact_trial_against_direct_new_policy(self):
        rng=np.random.default_rng(2341);n=119;D=9
        f=rng.normal(size=(n,D));q=rng.normal(0,.06,size=(n,4,2));k=rng.integers(4,size=n)
        p=rng.uniform(.1,1,size=(n,4,2,3));p/=p.sum(-1,keepdims=True)
        L=panel(f,q,k,p);s=Student(D,8.);s.beta=rng.normal(0,.04,size=s.beta.shape)
        x=rng.normal(size=D);q0=rng.normal(0,.08,size=(4,2));py=rng.random((4,4));py/=py.sum(1,keepdims=True)
        ri=np.arange(n);before=s.decide(f,q,k)
        a=values(s,x,q0,[0,1,2,3],1,py,L,(1.,2./3.,2.))
        for b in a:
            for w,res in a[b].items():
                expected=np.zeros(2)
                for y in range(4):
                    n1=s.copy();n1.update(x,q0,b,1,y,w);p1=n1.decide(f,q,k)
                    expected+=py[b,y]*np.array([(L.u[ri,p1]-L.u[ri,before]).sum(),(p1!=before).sum()])
                np.testing.assert_allclose(res,expected,atol=1e-12)
    def test_post_trial_outcome_changes_credit_not_frozen_choice(self):
        torch.set_num_threads(1)
        n=32;X=np.zeros((n,11),'f');p0=np.full((n,4,2,3),1./3,dtype='f');X[:,0]=1.
        n1=Credit(12,.002,.5);frozen=copy.deepcopy(n1.net)
        self.assertEqual(outcome(1,0).tolist(),[1,1]);self.assertEqual(outcome(1,3).tolist(),[2,0])
        before=np.full(n,1);after=np.full(n,4)
        t=np.full((n,4,2),-1);t[:,0]=outcome(1,0);t[:,1]=outcome(1,3)
        n1.record(X,p0,t,before,after,np.full(n,2));n1.learn(80,32)
        pc=predict(n1.net,X,p0)[0]
        p1=plan_prob(pc,4);p2=plan_prob(pc,1)
        self.assertGreater((p1[0]-p1[1])-(p2[0]-p2[1]),1.5)
        np.testing.assert_allclose(predict(frozen,X,p0),p0,atol=1e-6)
        np.testing.assert_array_equal(plan_prob(pc,0),[0.,0.,1.])

if __name__=='__main__':unittest.main()
