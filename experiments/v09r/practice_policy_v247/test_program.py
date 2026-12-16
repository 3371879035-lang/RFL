import json
from pathlib import Path
import unittest
import numpy as np
import torch
from program import PracticeRouter,TrialMemory,execution_policy,weight_hash,save_router,load_router

HERE=Path(__file__).resolve().parent

class PracticeTests(unittest.TestCase):
    def test_01_completed_trial_is_one_observation(self):
        net=PracticeRouter();memory=TrialMemory(net)
        z=torch.tensor([.1,.2,.7,1.,0.])
        empty=net(z,memory)
        self.assertEqual(empty['alpha'].tolist(),[1.,1.])
        self.assertEqual(len(memory.rows),0)
        for _ in range(3):net(z,memory)
        self.assertEqual(len(memory.rows),0)
        memory.observe('actual_episode_0',z,0,1.)
        one=net(z,memory)
        self.assertEqual(one['alpha'].tolist(),[2.,1.])
        self.assertEqual(one['beta'].tolist(),[1.,1.])
        memory.observe('actual_episode_1',z,1,0.)
        two=net(z,memory)
        np.testing.assert_allclose(two['alpha'],[1+np.exp(-1/32),1],atol=1e-7)
        np.testing.assert_allclose(two['beta'],[1,2],atol=1e-7)
        self.assertEqual(len(memory.rows),2)

    def test_02_written_kernel_matches_independent_equations(self):
        net=PracticeRouter();memory=TrialMemory(net)
        zs=np.array([[.1,.2,.7,1.,0.],[.2,.3,.5,1.,0.],[.05,.05,.9,0.,1.]],np.float32)
        hs=np.array([0,1,0]);ys=np.array([1.,0.,.25])
        for i in range(3):memory.observe(str(i),torch.tensor(zs[i]),int(hs[i]),float(ys[i]))
        z=torch.tensor([.1,.3,.6,1.,0.]);out=net(z,memory)
        w=np.exp(-4*np.abs(z.numpy().astype(float)-zs.astype(float)).sum(-1)-np.arange(2,-1,-1)/32)
        np.testing.assert_allclose(out['evidence'],w,atol=1e-7)
        identity=np.eye(2)[hs]
        np.testing.assert_allclose(out['alpha'],1+(w*ys)@identity,atol=2e-7)
        np.testing.assert_allclose(out['beta'],1+(w*(1-ys))@identity,atol=2e-7)

    def test_03_execution_is_the_declared_head(self):
        p={'q':torch.tensor([.3,.7,.7]),'probabilities':torch.tensor([.2,.4,.4])}
        self.assertTrue(torch.equal(execution_policy(p,0),p['probabilities']))
        self.assertEqual(execution_policy(p,1).tolist(),[0.,.5,.5])
        p['q']=torch.zeros(3)
        np.testing.assert_allclose(execution_policy(p,1),np.ones(3)/3)
        z=PracticeRouter().profile(p,[1.,0.])
        np.testing.assert_allclose(z,[.2,.4,.4,1,0])

    def test_04_weights_are_written_frozen_and_reloadable(self):
        net=PracticeRouter();memory=TrialMemory(net);before=weight_hash(net)
        self.assertEqual(sum(p.numel() for p in net.parameters()),115)
        self.assertTrue(all(not p.requires_grad for p in net.parameters()))
        for i in range(4):
            z=torch.tensor([.1,.2,.7,1.,0.]);net(z,memory)
            memory.observe(str(i),z,i%2,float(i%2))
        self.assertEqual(before,weight_hash(net))
        save_router(net,HERE/'unit1/router.pt')
        self.assertEqual(before,weight_hash(load_router(HERE/'unit1/router.pt')))

if __name__=='__main__':
    torch.set_num_threads(1);unittest.main(verbosity=2)
