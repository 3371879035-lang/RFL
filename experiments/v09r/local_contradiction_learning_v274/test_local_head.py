import unittest
from math import isclose
from local_head import Learner,LocalLearner,receive,choose_side
from boundary import Policy
from observe import NAMES

P=((1,),True);Q=((4,),False);N=10+len(NAMES);ROOT=Policy("test",P[0])
A=(0,-1,8,1);B=(0,-1,12,1)
def world(a,b):
    return dict(point=dict(atoms=[a,b]+[0]*(N-2)))

def old():
    def row(k,i,j,d):
        return dict(id=k,cycle=-1,atoms=world(i,j)["point"]["atoms"],y=2 if 1 in d else 0,delta=d)
    seen=[row("D",10,10,[-1,0]),row("O1",2,2,[1,0]),row("O2",2,3,[1,0])]
    return dict(before=ROOT.state(),macro=P[0],pair=(P,Q),columns=[A,B],rows=seen,
                structure=dict(kind="relative",default=None,other=dict(**{"from":P,"to":Q},test=None),
                               cycle=0,cases=[dict(pair=(P,Q),test=A)]))


class Local(unittest.TestCase):
    def test_control_matches_before_actual_conflict(self):
        a=LocalLearner(old());b=Learner(old())
        self.assertEqual(a.table(),b.table())
        self.assertEqual(a.ask([world(3,5),world(5,3)],True),b.ask([world(3,5),world(5,3)],True))

    def test_opposition_opens_while_parent_retains_good_support(self):
        a=LocalLearner(old())
        w=world(2,8)
        truth=a.note("real future",0,w,[True,True],[False,True])
        pre=a.table()
        op=a.respond(truth)["opened"]
        self.assertTrue(op["old_options_still_supported"])
        self.assertEqual(op["pair"],["real future","O2"])
        self.assertTrue(op["children"])
        oldp={h:s for h,_,__,s in pre}[op["parent"]]
        progeny=[p for h,_,__,p in a.table() if h==op["parent"] or h in op["children"]]
        self.assertAlmostEqual(sum(progeny),oldp)
        self.assertEqual(len(a.rows),len(old()["rows"])+1)
        self.assertTrue(all(not a.backed(h) for h in op["children"]))

    def test_new_child_only_qualified_on_subsequent_real_divergence(self):
        a=LocalLearner(old())
        _,r=receive(a,"observation",0,world(2,8),[[True,True],[False,True]])
        h=r["opened"]["children"][0]
        self.assertNotEqual(choose_side(h,world(2,8)["point"]["atoms"]),
                            choose_side(r["opened"]["parent"],world(2,8)["point"]["atoms"]))
        self.assertNotEqual(a.draft(0)[0],h)
        _,e=receive(a,"separate executed comparison",0,world(2,9),[[True,True],[False,True]])
        self.assertIn(h,e["new_support"])
        self.assertEqual(a.support[h],"separate executed comparison")
        self.assertEqual(a.policy(h).at(world(2,9)["point"]["atoms"]),P)

    def test_local_overlay_does_not_modify_the_other_existing_branch(self):
        a=LocalLearner(old());h=("local",A,True,(1,-1,10,1))
        self.assertEqual(a.policy(h).at(world(2,2)["point"]["atoms"]),Q)
        self.assertEqual(a.policy(h).at(world(2,9)["point"]["atoms"]),P)
        self.assertEqual(a.policy(h).at(world(10,2)["point"]["atoms"]),P)

    def test_no_viable_trigger_for_neutral_or_observed_separation(self):
        a=LocalLearner(old());x=world(2,8)
        _,e=receive(a,"no dominance",0,x,[[True,False],[False,True]])
        self.assertIsNone(e["opened"])
        _,e=receive(a,"same direction in its branch",0,world(10,4),[[True,True],[False,False]])
        self.assertIsNone(e["opened"])


if __name__=="__main__":
    unittest.main()
