"""Finite construction checks; synthetic tensors, no environment training."""
import json
import unittest
import numpy as np
import torch
from torch.nn import functional as F
from core import Network,LegacyNetwork,MemoryBank,packed,tensors,advance_recent,count_parameters,action_scores

torch.set_num_threads(1)

def example():
    rng=np.random.default_rng(5)
    ob=(rng.integers(0,2,(5,21,21),dtype=np.uint8),rng.normal(size=40).astype(np.float32),np.ones(16,bool))
    recent=tuple((rng.integers(0,2,(5,21,21),dtype=np.uint8),rng.normal(size=40).astype(np.float32),i) for i in (2,4,6))
    return ob,recent,MemoryBank().view()

class ModelTest(unittest.TestCase):
    def test_causal_packing(self):
        ob,recent,m=example();source=packed(ob,m,recent);b=tensors([source])
        self.assertEqual(b[-1].tolist(),[[2,4,6,16]])
        future=advance_recent(recent,ob,9)
        self.assertEqual(b[-1].tolist(),[[2,4,6,16]])
        self.assertEqual(tensors([packed(ob,m,future)])[-1].tolist(),[[4,6,9,16]])

    def test_temporal_order_and_control(self):
        ob,recent,m=example();a=tensors([packed(ob,m,recent)]);b=tensors([packed(ob,m,recent[::-1])])
        torch.manual_seed(1);flat=Network(False)
        torch.manual_seed(1);temporal=Network(True)
        self.assertEqual(count_parameters(flat),count_parameters(temporal))
        self.assertTrue(torch.equal(flat(a)['policies'],flat(b)['policies']))
        self.assertFalse(torch.equal(temporal(a)['policies'],temporal(b)['policies']))
        self.assertEqual(flat(a)['policies'].shape,(1,3,16))

    def test_actor_gradient_and_deployment(self):
        ob,recent,m=example();batch=tensors([packed(ob,m,recent)])
        net=Network(True);out=net(batch)
        scores=action_scores(out,'temporal-conditional',batch[1])
        self.assertTrue(torch.equal(scores,out['policies'][:,2]))
        F.cross_entropy(scores,torch.tensor([7])).backward()
        for module in (net.image,net.sequence,net.actor,net.condition):
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in module.parameters() if p.grad is not None),0.)

    def test_legacy_accepts_context_without_using_it(self):
        ob,recent,m=example();net=LegacyNetwork()
        a=net(tensors([packed(ob,m,recent)]));b=net(tensors([packed(ob,m,recent[::-1])]))
        self.assertTrue(torch.equal(a['q'],b['q']))
        self.assertEqual(count_parameters(net),213329)

if __name__=='__main__':unittest.main(verbosity=2)
