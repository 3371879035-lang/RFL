import unittest
from run_288 import Arena,Policy,Ledger,C,learn
from rfl_decisions import Edit
from rfl_whole_choice import PanelTap,decide

P=("current","proposed","ungated")


class WholeFeedbackTests(unittest.TestCase):
    def test_alternative_alone_passes_same_rule(self):
        z=dict(current=(1,0),proposed=(0,2),ungated=(3,0))
        costs={k:20 for k in z}
        self.assertEqual(decide(z,costs,P,False)["role"],"current")
        self.assertEqual(decide(z,costs,P,True)["role"],"ungated")

    def test_strictly_dominated_explanation_cannot_win(self):
        z=dict(current=(1,2),proposed=(3,2),ungated=(3,3))
        costs=dict(current=22,proposed=17,ungated=25)
        a=decide(z,costs,P,True)
        self.assertEqual(a["frontier"],("ungated",))
        self.assertEqual(a["role"],"ungated")

    def test_incomparable_profiles_do_not_get_scalarized(self):
        z=dict(current=(0,0),proposed=(3,0),ungated=(0,1))
        q=dict(current=20,proposed=22,ungated=25)
        a=decide(z,q,P[::-1],True)
        self.assertEqual(a["frontier"],("proposed","ungated"))
        self.assertEqual(a["role"],"ungated")

    def test_cheaper_only_breaks_equal_profile_tie(self):
        z=dict(current=(0,0),proposed=(3,0),ungated=(3,0))
        q=dict(current=20,proposed=20,ungated=23)
        self.assertEqual(decide(z,q,P[::-1],True)["role"],"proposed")

    def test_captures_runtime_objects_not_completed_fixtures(self):
        a=Arena(28877227)
        ids=a.allocate(0,2,"A")
        port=PanelTap(a,ids)
        p=Policy()
        u=Policy(((Edit(0,2,3,None,0,.4),),))
        for k in ids:
            port.session(k,p).finish()
            port.session(k,u).finish()
        who,v,cost=port.complete()
        self.assertIs(who["current"],p)
        self.assertIs(who["proposed"],u)
        self.assertEqual(len(v["current"]),2)
        self.assertGreater(cost["proposed"],0)

    def test_same_actor_returned_from_real_block(self):
        a=Arena(28877228)
        cfg=dict(C,batches=2,panel=3)
        n=cfg["discovery_ordinary"]+cfg["batches"]*cfg["ordinary_per_batch"]
        roots=a.allocate(0,n,"A")
        pane=a.allocate(100,3,"A")
        p=Policy()
        log,actor=learn(a,roots,pane,p,Ledger(True),"practice_choice",28877228,0,cfg)
        self.assertIn(log["choice"]["role"],log["choice"]["profiles"])
        self.assertEqual(len(log["choice"]["profiles"]["current"]),3)
        if log["choice"]["role"]=="current":
            self.assertIs(actor,p)


if __name__=="__main__":
    unittest.main()
