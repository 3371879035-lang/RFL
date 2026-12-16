"""Correct the first test's degenerate stimulus, without changing learner code."""
import unittest
import torch
from program import TrajectoryProgram,TrajectoryMemory

torch.set_num_threads(1)


class NondegenerateCredit(unittest.TestCase):
    @torch.inference_mode()
    def test_distinct_step_errors_produce_distinct_prefix_time_credit(self):
        net=TrajectoryProgram(); memory=TrajectoryMemory(net)
        for i in range(7):
            stage=i%2; x=[1.,float(stage),0.,0.,0.]; nxt=[1.,float(stage+1),0.,0.,0.]
            p=net(x,[1.,0.],memory)
            memory.observe(str(i),x,stage,[float(stage),0.],nxt,bool(stage),p)
        self.assertEqual(len(memory),7)
        self.assertEqual(len(memory.credit_indices),6)
        self.assertEqual(len(memory.episode_credits),3)
        self.assertGreater(float((memory.credit_step-memory.credit_path).abs().max()),.1)
        ds=net.distances(torch.tensor([[1.,0.,0.,0.,0.]]),memory.source)
        a=net.read_joint(ds,memory.action,memory,'episode_step')
        b=net.read_joint(ds,memory.action,memory,'episode_path')
        torch.testing.assert_close(a[4],b[4]); torch.testing.assert_close(a[2],b[2])
        aa=a[1].reshape(1,3,7,3); bb=b[1].reshape(1,3,7,3)
        torch.testing.assert_close(aa/aa.sum(-2,keepdim=True),bb/bb.sum(-2,keepdim=True),atol=2e-6,rtol=2e-5)
        self.assertGreater(float((aa.sum(-2)-bb.sum(-2)).abs().max()),1e-4)


if __name__=='__main__': unittest.main(verbosity=2)
