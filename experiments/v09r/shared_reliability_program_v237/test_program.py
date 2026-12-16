import math
from pathlib import Path
import unittest
import torch
from program import SharedProgram, ConditionalMemory, save_model, load_model, weight_hash


class Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.net=SharedProgram()

    def example(self):
        source=torch.tensor([[-1.,0.,0.,0.,0.],[1.,0.,0.,0.,0.],[-1.,1.,0.,0.,0.],[1.,1.,0.,0.,0.]])
        query=torch.tensor([[-1.,0.,0.,0.,0.],[1.,0.,0.,0.,0.]])
        identity=torch.eye(3)[torch.tensor([0,0,1,1])]
        d=self.net.distances(query,source)
        return d,identity

    def test_partition_and_quadratic_solution(self):
        d,identity=self.example()
        w=self.net.evidence_weights(d,identity,'shared_local')
        g=torch.exp(-torch.arange(3,-1,-1)/12)[None,None]
        h=g*torch.exp(-d[0])[:,None]*identity.T[None]
        remainder=g-h
        b=h+remainder/(1+remainder.sum(-1,keepdim=True))
        torch.testing.assert_close(h+remainder,g.expand_as(h))
        self.assertTrue(bool((b<=g+1e-7).all()))
        self.assertTrue(bool((w>=0).all()))
        torch.testing.assert_close(w.sum(-1),torch.ones(2,3))
        e=torch.tensor([[.1,.8],[.5,.2],[.3,.7],[.4,.6]])
        estimate=w@e
        gradient=(b[:,:,:,None]*(estimate[:,:,None,:]-e)).sum(2)
        torch.testing.assert_close(gradient,torch.zeros_like(gradient),atol=3e-7,rtol=0)

    def test_missing_match_and_exact_match_share_without_branch(self):
        sources=torch.zeros(4,5)
        identity=torch.eye(3)[torch.zeros(4,dtype=torch.long)]
        w=self.net.evidence_weights(self.net.distances(torch.zeros(1,5),sources),identity,'shared_local')
        expected=torch.exp(-torch.arange(3,-1,-1)/12)
        expected/=expected.sum()
        torch.testing.assert_close(w[0],expected.expand(3,-1))

    def test_constant_error_not_diluted_by_zero_prior(self):
        d,identity=self.example()
        w=self.net.evidence_weights(d,identity,'shared_local')
        estimate=w@torch.full((4,21),.7)
        torch.testing.assert_close(estimate,torch.full((2,3,21),.7))

    def test_current_condition_still_changes_reliability(self):
        d,identity=self.example()
        errors=torch.tensor([[0.,1.],[1.,0.],[0.,1.],[1.,0.]])
        estimate=self.net.evidence_weights(d,identity,'shared_local')@errors
        self.assertLess(float(estimate[0,0,0]),float(estimate[0,0,1]))
        self.assertGreater(float(estimate[1,0,0]),float(estimate[1,0,1]))

    @torch.inference_mode()
    def test_actual_error_stays_prequential_and_once(self):
        m=ConditionalMemory(self.net)
        x=[0.]*5
        p=self.net(x,[1.,0.],m)
        before=weight_hash(self.net)
        m.observe('one',x,0,[1.,0.],[0.,1.,0.,0.,0.],True,p)
        torch.testing.assert_close(m.errors[0],torch.full((21,),math.sqrt(1.7)))
        self.assertFalse(m.observe('one',x,0,[1.,0.],[0.,1.,0.,0.,0.],True,p))
        self.assertEqual(len(m),1)
        next_p=self.net([1.,0.,0.,0.,0.],[1.,0.],m)
        torch.testing.assert_close(next_p['loss_state'],m.errors[0].expand(3,-1))
        self.assertEqual(weight_hash(self.net),before)

    def test_equivalent_scope_prior_still_invariant(self):
        d=torch.tensor([[[0.,1.,2.]],[[2.,0.,1.]]])
        identity=torch.tensor([[1.,0.,0.],[1.,0.,0.],[1.,0.,0.]])
        count=self.net.equivalent_scope_counts(d,identity)[:,0,0]
        original=(-24*torch.tensor([.1,.2])-count.log()).softmax(0)
        duplicate=torch.cat((d,d[:1]))
        count=self.net.equivalent_scope_counts(duplicate,identity)[:,0,0]
        copied=(-24*torch.tensor([.1,.2,.1])-count.log()).softmax(0)
        torch.testing.assert_close(original,torch.stack((copied[0]+copied[2],copied[1])))

    def test_frozen_written_weights_and_reload(self):
        torch.manual_seed(13); a=SharedProgram()
        torch.manual_seed(101); b=SharedProgram()
        self.assertEqual(weight_hash(a),weight_hash(b))
        self.assertTrue(all(not p.requires_grad for p in a.parameters()))
        path=Path(__file__).resolve().parent/'unit1/program.pt'
        save_model(a,path)
        self.assertEqual(weight_hash(a),weight_hash(load_model(path)))


if __name__=='__main__':
    unittest.main(verbosity=2)
