import unittest
import numpy as np
from mechanism import Language,FeedbackLearner,FULL,PLAN,EXEC
from relay import Relay
class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.l=Language()
    def test_frozen_grammar(self):
        l=self.l;self.assertEqual(l.tab.shape,(16,133));self.assertEqual(len(set(map(tuple,l.tab.T))),133)
        for h in range(1,133):
            pred=[(1+(h-1)%4)*int(all((x>>j)&1==v for j,v in l.shape[(h-1)//4])) for x in range(16)]
            np.testing.assert_array_equal(l.tab[:,h],pred)
        self.assertEqual(sum(v.numel() for v in l.net.parameters()),145);self.assertFalse(any(v.requires_grad for v in l.net.parameters()))
    def test_alias_even_after_arbitrary_patch(self):
        d=np.arange(16)%5;z=np.zeros(16,int);a,b=Relay(d,z),Relay(z,d)
        for x in range(16):
            for cp in range(5):
                for ce in range(5):
                    f=a.deliver(x,2,FULL,(cp,ce));g=b.deliver(x,2,FULL,(cp,ce))
                    self.assertEqual(f.row(),g.row())
                    self.assertEqual(a.read(f.event)==b.read(g.event),d[x]==0)
    def test_updated_hypothesis_not_double_counting_own_edit(self):
        l=self.l;a=FeedbackLearner(l,range(16));h=10
        env=Relay(l.tab[:,h],np.zeros(16,int));actual=h*l.size
        for x in range(16):
            f=env.deliver(x,3,FULL,l.commands((h,1),x));a.observe(f);a.note_audit(f.event,env.read(f.event))
        ids,lo=a.fit();self.assertEqual(ids.tolist(),[actual]);self.assertEqual(lo,0)
        env.p[:]=0
        x=int(np.flatnonzero(l.tab[:,h])[0]);f=env.deliver(x,1,FULL,(0,0));a.observe(f);a.note_audit(f.event,env.read(f.event))
        ids,lo=a.fit();self.assertNotIn(actual,ids);self.assertGreater(lo,0);self.assertEqual(len(a.facts),17)
    def test_equal_full_scores_do_not_certify_wrong_module(self):
        l=self.l;z=np.zeros(16,int);env=Relay(np.ones(16,int),z);a=FeedbackLearner(l,range(16));can=(0,1)
        pairs=[(env.deliver(2,2,s,(0,0)),env.deliver(2,2,s,l.commands(can,2))) for s in (FULL,PLAN,EXEC)]
        self.assertTrue(pairs[0][0].failed and not pairs[0][1].failed)
        attempt=a.write_from_trial(can,pairs);self.assertEqual(a.prog,(0,0));self.assertIn("contradicted",attempt["trial_verdict"])
        self.assertEqual(a.write_from_trial(can,pairs,True)["after"],can)
if __name__=="__main__":unittest.main(verbosity=2)
