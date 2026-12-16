import unittest
from revision import Policy,offered,strategy,learn_receipts,infer

class Test(unittest.TestCase):
    def test_can_restore_prior_behavior_without_erasing_receipts(self):
        p=Policy("prior",[11]);a=[0]*155
        q=p.rewrite({"from":p.origin,"to":strategy([],False),"test":None})
        r=q.rewrite({"from":strategy([],False),"to":p.origin,"test":None})
        self.assertEqual(q.at(a),((),False))
        self.assertEqual(r.at(a),p.origin)
        self.assertEqual(len(r.rules),2)
    def test_same_actual_grid_has_different_comparators(self):
        p=((),False);origin=((11,),True);alt=((11,),False)
        choices=[p,((),True),alt,origin]
        replies=[[False,True],[True,True],[False,False],[True,False]]
        g=dict(id="r",policy="live",current=p,atoms=[0]*155,
           grid=[dict(cell=k,strategy=s,run=dict(req=q)) for k,(s,q) in enumerate(zip(choices,replies))])
        a=learn_receipts(g,"current",origin,0);b=learn_receipts(g,"initial_reference",origin,0)
        self.assertEqual(a[-1]["y"],0)
        self.assertEqual(b[-1]["y"],1)
        self.assertEqual(a[0]["delta"],[1,0])
        self.assertEqual(b[0]["delta"],[0,1])
        self.assertEqual(infer(a,0)["to"],((),True))
    def test_no_persistent_candidate_without_current_real_support(self):
        e=dict(id="a",cycle=0,atoms=[0]*155,y=2,**{"from":((11,),True),"to":((11,),False)})
        self.assertIsNone(infer([e],1))
    def test_next_word_uses_real_inquiry_history_or_restore(self):
        p=((11,),True);atom=[0]*155
        self.assertEqual(offered(atom,[2,14],p,p,[]),())
        row=dict(atoms=atom,**{"from":p,"to":((),True)})
        self.assertNotEqual(offered(atom,[2,14],p,p,[row]),())
        self.assertEqual(offered(atom,[2,14],((),False),p,[row]),p[0])
if __name__=="__main__":unittest.main(verbosity=2)
