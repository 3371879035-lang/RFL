"""Arithmetic, chronology, and one-factor identities; no task-simulator calls."""
import math
import unittest
import torch
import program as p

X = [1,0,0,0,0]; G = [1,0]


def event(n,x,a,f,done):
    return dict(id=str(n),source=x,action=a,feedback=f,next=x,terminal=done)


class MathTests(unittest.TestCase):
    def setUp(self):
        self.core = p.old.load_net(p.CHECKPOINT)
        self.net = p.EvidenceRead(self.core)
        self.mem = p.EvidenceMemory(self.core)

    def test_logscore_sign_and_ties(self):
        s,l = torch.tensor(.4), torch.tensor(.9)
        self.assertAlmostEqual(p.score_difference(torch.tensor(0.),s,l).item(),math.log(.6/.1),places=5)
        self.assertAlmostEqual(p.score_difference(torch.tensor(1.),s,l).item(),math.log(.4/.9),places=5)
        self.assertEqual(p.score_difference(torch.tensor(.5),s,s).item(),0.)

    def test_pending_then_one_return_per_real_event(self):
        net,mem=self.net,self.mem
        pred=net(X,G,mem)
        self.assertIsNone(mem.observe_scored(event(0,X,0,[0,0],False),G,pred))
        self.assertEqual(len(mem.deltas),0)
        torch.testing.assert_close(net(X,G,mem)['mean'],torch.full((3,),.5))
        done=mem.observe_scored(event(1,X,0,[1,0],True),G,net(X,G,mem))
        self.assertEqual(done['ids'],['0','1'])
        torch.testing.assert_close(torch.tensor(done['targets']),torch.tensor([.95,1.]))
        self.assertEqual(done['deltas'],[0.,0.])
        # Two visits in one completed episode contribute one total unit to this query/action.
        self.assertAlmostEqual(net(X,G,mem)['long'][0].item(),(1+(.95+1)/2)/3,places=6)

    def test_horizon_identity_and_conditional_scores(self):
        core,net,mem=self.core,self.net,self.mem
        short=p.old.OutcomeValueNet(**{**core.config,'time_constant':4.})
        prior=p.old.weight_hash(net); ds=[]
        for i,y in enumerate([1]*10+[0]*4):
            pred=net(X,G,mem)
            torch.testing.assert_close(pred['long'],core(X,G,mem)['mean'],atol=0,rtol=0)
            torch.testing.assert_close(pred['short'],short(X,G,mem)['mean'],atol=2e-7,rtol=0)
            fixed=net(X,G,mem,feedback=False)
            torch.testing.assert_close(fixed['mean'],(pred['short']+pred['long'])/2)
            expected=sum(math.exp(-(i-1-j)/12)*d for j,d in enumerate(ds))
            self.assertAlmostEqual(pred['log_odds'][0].item(),expected,places=5)
            self.assertEqual(pred['short_share'][1:].tolist(),[.5,.5])
            ps=pred['short'][0].item();pl=pred['long'][0].item()
            pre=math.log(ps/pl) if y else math.log((1-ps)/(1-pl))
            done=mem.observe_scored(event(i,X,0,[y,1-y],True),G,pred)
            self.assertAlmostEqual(done['deltas'][0],pre,places=5)
            ds.append(pre)
        self.assertGreater(net(X,G,mem)['short_share'][0].item(),.5)
        self.assertEqual(p.old.weight_hash(net),prior)
        self.assertFalse(any(v.requires_grad for v in net.parameters()))


if __name__=='__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
