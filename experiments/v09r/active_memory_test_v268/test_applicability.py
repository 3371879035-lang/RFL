import unittest
from applicability import Memory,packet,choose,infer_weighted
from revision import strategy

A=strategy([11],True);B=strategy([],True);C=strategy([5],True)
X=[5]*155
def event(id,before,other,req,c=0):
    s=(before,(before[0],not before[1]),other,(other[0],not other[1]))
    return dict(id=id,cycle=c,current=before,atoms=X,policy="p"+str(c),
        grid=[dict(cell=k,strategy=n,run=dict(req=r)) for k,(n,r) in enumerate(zip(s,req))])
def case(id,before):
    return (dict(id=id,point=dict(atoms=X,public=dict(go=[1,12]))),
            dict(chosen=before,req=[False,True]))

class T(unittest.TestCase):
    def test_calibration_depends_on_true_previously_unknown_observation(self):
        m=Memory();m.deposit(event("old",B,A,[[True,True],[True,True],[False,True],[False,True]]))
        b=event("now",A,B,[[False,True],[False,True],[False,False],[False,False]],1)
        expect=[m.forecast(A,p["strategy"],X) for p in b["grid"][1:]]
        self.assertGreater(expect[1]["relations"][2],expect[1]["direct"][2])
        self.assertEqual(expect[1]["w"],.5)
        feedback=m.receive(b,expect)
        self.assertEqual(feedback[1]["label"],0)
        self.assertLess(feedback[1]["subsequent_weight"],.5)
    def test_active_prefers_to_disagree_where_real_older_cells_exist(self):
        m=Memory();m.deposit(event("old",B,A,[[True,True],[True,True],[False,True],[False,True]]))
        menu=[case("earliest",C),case("meaningful",A)]
        p=choose(menu,A,[],m,"active")
        self.assertEqual(p["earliest"],"earliest")
        self.assertEqual(p["chosen"]["id"],"meaningful")
        self.assertGreater(p["chosen"]["information"],p["earliest_information"])
        self.assertEqual(choose(menu,A,[],m,"calibrated")["chosen"]["id"],"earliest")
        self.assertEqual(len(m.events),1)
    def test_direct_comparison_does_not_get_double_vote(self):
        m=Memory();m.deposit(event("same",A,B,[[False,True],[False,True],[True,True],[True,True]]))
        p=m.forecast(A,B,X)
        self.assertEqual(p["relations"],p["direct"]);self.assertEqual(p["extra"],0)
        self.assertAlmostEqual(p["js"],0.)
    def test_cannot_synthesize_without_fresh_real_repair(self):
        z=dict(id="old",cycle=1,atoms=X,y=2,recorded_cells=[1,2],**{"from":A,"to":B})
        self.assertIsNone(infer_weighted([z],2,Memory()))
if __name__=="__main__":unittest.main(verbosity=2)
