"""Targeted correction: compare the exact float32 observations used by the network."""
import unittest
from dataclasses import asdict
import numpy as np
import torch
import arithmetic as ar
from program import ValueProgram
from test_program import prefix,arrays

torch.set_num_threads(1)


class TestTarget(unittest.TestCase):
    @torch.inference_mode()
    def test_frozen_target_with_identical_observation_wire(self):
        net=ValueProgram();m=prefix(net,'goal_bellman',4)
        x=np.array([1.,0.,0.,.03,-.02],np.float32);nxt=np.array([1.,1.,0.,.03,-.02],np.float32)
        p=net(x,[1.,0.],m,'goal_bellman');old_errors=m.value_errors.clone()
        hist=[dict(e,source=np.array(e['source'],np.float32).astype(float).tolist(),next=np.array(e['next'],np.float32).astype(float).tolist()) for e in m.rows]
        queries=np.array([x]+[e['next'] for e in hist if not e['terminal']]+[nxt],np.float32).astype(float)
        c=asdict(net.config);ad=dict(time_constants=net.time_constants,error_time_constant=12,eta=24)
        r=ar.read(queries,hist,arrays(m),m.profiles.numpy(),'goal_bellman',c,ad,[1.,0.])
        q,mean,critic=ar.plan(r,hist,[1.,0.],c,'goal_bellman')
        target,_,continuation=ar.observed_target(r,critic,dict(feedback=[1.,0.],terminal=False),[1.,0.],c,'goal_bellman')
        np.testing.assert_allclose(p['q'].numpy(),q,atol=4e-6)
        m.observe('actual-new',x,0,[1.,0.],nxt,False,p)
        self.assertEqual(len(m),5);self.assertEqual(m.last_value_score['target_memory_size'],4)
        self.assertEqual(m.last_value_score['forecast_memory_size'],4)
        self.assertAlmostEqual(m.last_value_score['target'],target,places=5)
        self.assertAlmostEqual(m.last_value_score['continuation'],continuation,places=5)
        np.testing.assert_allclose(m.last_value_score['error'],(mean[:,0]-target)**2,atol=4e-6)
        torch.testing.assert_close(old_errors,m.value_errors[:4],atol=0,rtol=0)


if __name__=='__main__':unittest.main(verbosity=2)
