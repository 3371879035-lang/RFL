import math
from pathlib import Path
import unittest
import torch
from program import ConditionalProgram, ConditionalMemory, save_model, load_model, weight_hash


class Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.net = ConditionalProgram()

    def test_score_not_blind_to_different_successors(self):
        # Same immediate feedback, opposite successor coordinate.
        a = self.net.joint_encoder(torch.tensor([0.,0.,-1.,0.,0.,0.,0.,0.]))
        b = self.net.joint_encoder(torch.tensor([0.,0.,1.,0.,0.,0.,0.,0.]))
        atoms = torch.stack((a,b))
        distance = torch.linalg.vector_norm(atoms[:,None]-atoms[None],dim=-1)
        distributions = torch.eye(2)
        loss,_,_ = self.net.energy(distributions,atoms,distance,a)
        self.assertEqual(float(loss[0]),0.)
        self.assertAlmostEqual(float(loss[1]),2/math.sqrt(5),places=6)
        immediate,_,_ = self.net.energy(distributions,atoms[:,:2],torch.zeros(2,2),a[:2])
        torch.testing.assert_close(immediate,torch.zeros(2))

    def test_stochastic_score_rewards_correct_distribution(self):
        atoms = torch.tensor([[0.],[1.]])
        distance = torch.tensor([[0.,1.],[1.,0.]])
        probability = torch.tensor([[.8,.2],[1.,0.],[.5,.5],[0.,1.]])
        zero,_,_ = self.net.energy(probability,atoms,distance,atoms[0])
        one,_,_ = self.net.energy(probability,atoms,distance,atoms[1])
        expected = .8*zero+.2*one
        self.assertEqual(int(expected.argmin()),0)
        self.assertAlmostEqual(float(expected[0]),.16,places=6)

    def test_conditional_errors_change_current_allocation(self):
        m = ConditionalMemory(self.net)
        for i,sign in enumerate((-1.,1.)):
            x = [sign,0.,0.,0.,0.]
            p = self.net(x,[1.,0.],m)
            m.observe(str(i),x,0,[1.,0.],x,True,p)
        # Synthetic error fixture isolates retrieval, not a task result.
        m.errors.fill_(.4)
        m.errors[0,0],m.errors[0,1] = 0.,1.
        m.errors[1,0],m.errors[1,1] = 1.,0.
        left = self.net([-1.,0.,0.,0.,0.],[1.,0.],m)['allocation'][0]
        right = self.net([1.,0.,0.,0.,0.],[1.,0.],m)['allocation'][0]
        self.assertGreater(float(left[0]),float(left[1]))
        self.assertGreater(float(right[1]),float(right[0]))

    def test_equivalent_description_has_no_extra_prior_vote(self):
        d = torch.tensor([[[0.,1.,2.]],[[2.,0.,1.]]])
        identity = torch.tensor([[1.,0.,0.],[1.,0.,0.],[1.,0.,0.]])
        counts = self.net.equivalent_scope_counts(d,identity)[:,0,0]
        base = (-24*torch.tensor([.1,.2])-counts.log()).softmax(0)
        dd = torch.cat((d,d[:1]),0)
        counts = self.net.equivalent_scope_counts(dd,identity)[:,0,0]
        duplicated = (-24*torch.tensor([.1,.2,.1])-counts.log()).softmax(0)
        torch.testing.assert_close(base,torch.stack((duplicated[0]+duplicated[2],duplicated[1])))

    def test_actual_event_scored_once_without_parameter_update(self):
        m = ConditionalMemory(self.net)
        x,goal = [0.]*5,[1.,0.]
        p = self.net(x,goal,m)
        before = weight_hash(self.net)
        m.observe('a',x,0,[1.,0.],[0.,1.,0.,0.,0.],True,p)
        expected = math.sqrt(.5+.2+1.)
        torch.testing.assert_close(m.errors[0],torch.full((21,),expected))
        self.assertEqual(m.last_score['forecast_memory_size'],0)
        self.assertFalse(m.observe('a',x,0,[1.,0.],[0.,1.,0.,0.,0.],True,p))
        self.assertEqual(len(m),1)
        self.assertEqual(weight_hash(self.net),before)

    def test_explicit_weights_and_saved_program(self):
        torch.manual_seed(11); a = ConditionalProgram()
        torch.manual_seed(97); b = ConditionalProgram()
        self.assertEqual(weight_hash(a),weight_hash(b))
        self.assertTrue(all(not p.requires_grad for p in a.parameters()))
        path = Path(__file__).resolve().parent/'unit1'/'program.pt'
        save_model(a,path)
        self.assertEqual(weight_hash(a),weight_hash(load_model(path)))


if __name__ == '__main__':
    unittest.main(verbosity=2)
