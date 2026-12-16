import unittest
from compose_policy import Policy,WholePractice,learn_case,propose,preference
from revision import Policy as Previous
from observe import NAMES

P=((1,),True)
Q=((2,),False)
Z=((7,),True)
ROOT=Policy("root",P[0])
N=10+len(NAMES)


def atoms(k,j=0):
    return [k,j]+[0]*(N-2)


def simple(a,b,test=None):
    return {"from":a,"to":b,"test":test}


def data(name,cycle,x,delta):
    return dict(id=name,cycle=cycle,atoms=x,delta=delta,y=preference(delta))


def fixture(i,x,a,b,out_1,out_2):
    row=dict(point=dict(atoms=x))
    test=dict(task=i,roles=("primary","rival"),runs=[dict(chosen=a,req=out_1),dict(chosen=b,req=out_2)])
    return row,test


class Split(unittest.TestCase):
    def test_plain_policy_and_extension(self):
        a=simple(P,Q,(0,-1,4,1))
        self.assertEqual(ROOT.rewrite(a).id,Previous("root",P[0]).rewrite(a).id)
        self.assertEqual(ROOT.rewrite(a).at(atoms(1)),Q)
        self.assertEqual(ROOT.rewrite(a).at(atoms(5)),P)
        self.assertEqual(ROOT.rewrite(a).rewrite(simple(Q,Z)).at(atoms(1)),Z)

    def test_feature_is_derived_from_opposite_actual_effects(self):
        rows=[data("loss",3,atoms(2),[-1,0]),data("gain",3,atoms(10),[1,0]),
              data("mixed",3,atoms(12),[-1,1])]
        assert rows[-1]["y"]==1
        q=learn_case((P,Q),rows,3)
        self.assertEqual(q["test"],(0,-1,12,0))
        self.assertEqual(q["default_witness"],["loss"])
        self.assertEqual(q["other_witness"],["gain"])
        self.assertIsNone(learn_case((P,Q),rows[1:],3))
        self.assertIsNone(learn_case((P,Q),rows,4))

    def test_no_scope_when_the_opposed_effect_was_from_different_programs(self):
        alt=simple(P,Q)
        a,x=fixture("bad",atoms(2),P,Q,[True,True],[False,True])
        b,y=fixture("good",atoms(10),P,Q,[False,True],[True,True])
        c=propose(ROOT,None,alt,"primary",[x,y],{"bad":a,"good":b},WholePractice(),1)
        self.assertEqual(ROOT.rewrite(c).at(atoms(2)),P)
        self.assertEqual(ROOT.rewrite(c).at(atoms(10)),Q)
        original=WholePractice()
        original.record(0,[dict(id="different",cycle=0,atoms=atoms(2),**{"from":Z,"to":Q},
                                before=[True,True],after=[False,True],kept=False)])
        self.assertIsNone(propose(ROOT,None,alt,"primary",[y],{"good":b},original,1))

    def test_reverse_nomination_uses_factual_opposite_orientation(self):
        alt=simple(P,Q)
        a,x=fixture("bad",atoms(2),P,Q,[True,True],[False,True])
        b,y=fixture("good",atoms(10),P,Q,[False,True],[True,True])
        z=propose(ROOT,None,alt,"rival",[x,y],{"bad":a,"good":b},WholePractice(),1)
        self.assertEqual(z["cases"][0]["pair"],(Q,P))
        self.assertEqual(ROOT.rewrite(z).at(atoms(2)),P)
        self.assertEqual(ROOT.rewrite(z).at(atoms(10)),Q)

    def test_compiler_uses_two_views_of_one_incumbent_not_sequential_edits(self):
        left=simple(P,Q,(1,-1,6,1))
        right=simple(P,Z)
        c=dict(kind="relative",default=left,other=right,
               cases=[dict(pair=(Q,Z),test=(0,-1,10,0),witness=("archive","current"))])
        p=ROOT.rewrite(c)
        self.assertEqual(p.at(atoms(20,1)),Z)
        self.assertEqual(p.at(atoms(2,1)),Q)
        self.assertEqual(p.at(atoms(20,9)),P) # not the proved ordered pair
        self.assertEqual(p.rewrite(simple(Z,Q)).at(atoms(20,1)),Q)
        other={**c,"cases":[{**c["cases"][0],"witness":("different","metadata")}]}
        self.assertEqual(p.id,ROOT.rewrite(other).id)


if __name__=="__main__":unittest.main()
