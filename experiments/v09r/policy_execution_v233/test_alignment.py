"""Tests of the new probability/gradient semantics, not old environment reruns."""
import unittest
import numpy as np
import torch
from core import MemoryBank,Network,LegacyNetwork,packed,policy_probabilities,expected_policy_value,q_policy_objective,count_parameters
from learning import Agent

torch.set_num_threads(1)

def source():
    ob=(np.zeros((5,21,21),np.uint8),np.zeros(40,np.float32),np.arange(16)<5)
    return packed(ob,MemoryBank().view())

class Alignment(unittest.TestCase):
    def test_actual_sampler_uses_policy_not_argmax(self):
        agent=Agent('generic',13,'temporal-AWR-sampled',None)
        with torch.no_grad():
            agent.state.net.actor[-1].weight.zero_();agent.state.net.actor[-1].bias.zero_()
        rng=np.random.default_rng(5);seen=[]
        for _ in range(256):
            a=agent.choose(agent.state,source(),0.,rng);seen.append(a)
            np.testing.assert_allclose(agent.last_decision['probabilities'][:5],[.2]*5,atol=1e-8)
            self.assertEqual(sum(agent.last_decision['probabilities'][5:]),0.)
            self.assertGreater(agent.last_decision['chosen_probability'],0)
        self.assertEqual(set(seen),set(range(5)))

    def test_q_control_preserves_original_choice_rule(self):
        agent=Agent('generic',17,'Q-reference',None);src=source()
        scores,_=agent.scores(agent.state,src)
        a=np.random.default_rng(19);b=np.random.default_rng(19)
        for _ in range(100):
            expected=int(b.choice(np.arange(5))) if b.random()<.3 else int(scores.argmax())
            self.assertEqual(agent.choose(agent.state,src,.3,a),expected)

    def test_policy_target_is_expectation_not_max(self):
        p=policy_probabilities(torch.tensor([[np.log(3.),0.,9.]]),torch.tensor([[True,True,False]]))
        q=torch.tensor([[0.,4.,100.]])
        self.assertAlmostEqual(float(expected_policy_value(p,q)),1.,places=6)
        self.assertEqual(float(p[0,2]),0.)

    def test_actor_gradient_favors_higher_q_without_cloning_action(self):
        logits=torch.zeros((1,3,2),requires_grad=True)
        q=torch.tensor([[0.,2.]],requires_grad=True)
        loss,_,_=q_policy_objective({'policies':logits,'q':q},torch.tensor([[True,True]]))
        loss.backward();self.assertIsNone(q.grad)
        after=(logits-.5*logits.grad).softmax(-1)
        self.assertTrue(bool((after[:,:,1]>.5).all()))
        self.assertEqual(count_parameters(Network(True)),333666)
        self.assertEqual(count_parameters(LegacyNetwork()),213329)

if __name__=='__main__':unittest.main(verbosity=2)
