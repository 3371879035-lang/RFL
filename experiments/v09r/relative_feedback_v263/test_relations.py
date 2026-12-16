from itertools import product
import unittest
from relations import Basis,Policy,public_tests,Y,run

def fact(j,x,effect):
    y={1:0,0:1,2:2}[effect]
    return dict(id=str(j),atoms=list(x),delta=[-1 if effect==1 else 1 if effect==2 else 0],y=y)

class Test(unittest.TestCase):
    def test_actual_differences_compose_without_third_contact(self):
        inp=((0,-1,1),(1,-1,1))
        o=Basis(inp,1)
        for j,x in enumerate([(0,0),(1,0),(0,1)]):o.add(fact(j,x,2 if x[0]^x[1] else 1))
        self.assertEqual(o.code_at([1,1]),1)
        self.assertEqual(len(o.basis),2)
        a=Policy(o.deploy())
        for b in product(range(2),repeat=2):self.assertEqual(a.at(b),bool(b[0]^b[1]))
    def test_three_categories_need_interaction_and_are_not_an_ordinal_reward(self):
        inp=((0,-1,1),(1,-1,1))
        a,b=[Basis(inp,k) for k in (1,2)]
        for i,(x,y) in enumerate(product(range(2),repeat=2)):
            q=fact(i,(x,y),2 if x and y else 1 if x and not y else 0)
            a.add(q);b.add(q)
        self.assertIsNotNone(a.contradiction)
        self.assertIsNone(b.contradiction)
        self.assertEqual([b.code_at(o) for o in product(range(2),repeat=2)],[0,0,1,2])
    def test_unresolved_and_observational_contradiction(self):
        m=Basis(((0,-1,1),),1)
        r=fact("first",[0],1);m.add(r);m.add(fact("real repeat",[0],1))
        self.assertEqual(len(m.basis),0)
        self.assertIsNone(m.code_at([1]))
        m.add(fact("different real result",[0],2))
        self.assertEqual(m.contradiction,["first","different real result"])
    def test_yoke_never_requests_another_physical_pair(self):
        x=[fact("a",[0,0],1),fact("b",[1,1],2)]
        ticket=[dict(id="999",atoms=[0,1])]
        features=((0,-1,1),(1,-1,1));terms=((0,-1),(1,-1))
        a,_,_=run(x,ticket,terms,features,{},lambda k:fact(k,[0,1],2),1,"growth")
        def forbidden(k):raise AssertionError(k)
        b,_,_=run(x,ticket,terms,features,{},forbidden,1,"relations_yoked",a["journal"])
        self.assertEqual(a["journal"][0]["fact"],b["journal"][0]["fact"])
if __name__=="__main__":unittest.main(verbosity=2)
