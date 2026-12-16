from types import SimpleNamespace
import unittest
import numpy as np
from transport import joint,conditional,choose,packet_catalogue,initial,run

class T(unittest.TestCase):
    def test_same_leaf_has_joint_uncertainty(self):
        a=np.array([1,1,1])
        q=joint(a,a,np.asarray(True));p=joint(a,a,np.asarray(False))
        self.assertAlmostEqual(q.sum(),1.)
        self.assertAlmostEqual(p.sum(),1.)
        self.assertGreater(np.trace(q),np.trace(p))
        self.assertTrue(np.allclose(q,q.T))
    def test_orientation_reversal_is_an_exchange(self):
        self.assertTrue(np.allclose(conditional(np.asarray(0)),.5))
        self.assertTrue(np.allclose(conditional(np.asarray(1))+conditional(np.asarray(-1)),1.))
    def test_select_only_real_same_clock_siblings(self):
        def e(a,b,t,y):return dict(id=a,parent=b,at=t,atoms=[y]*10,step=[0])
        q=packet_catalogue([e("a","x",1,0),e("b","x",1,1),e("c","x",2,2),e("d","z",1,0),e("e","z",1,1)])
        self.assertEqual({tuple(o["ids"]) for o in q},{("a","b"),("d","e")})
        self.assertEqual(len(initial(q,9)),2)
    def test_discrimination_uses_which_side_changes_not_just_more_sites(self):
        book=SimpleNamespace(pos={x:i for i,x in enumerate("abcd")})
        ks=[0,0b0110];n=np.ones((2,2,3),int);u=np.array([.5,.5]);w=np.full((2,2,2),1/8)
        cards=[dict(source="s",ids=list("bc")),dict(source="t",ids=list("ad")),dict(source="u",ids=list("ab"))]
        a=choose(book,(ks,n,u,w),cards,"relative_active")
        self.assertEqual(a["packet"]["ids"],list("ab"))
        self.assertGreater(a["relative_mi"],0)
    def test_public_catalogue_is_not_limited_to_machine_integer(self):
        book=SimpleNamespace(pos={"a":0,"b":130})
        ks=[0,1<<130];n=np.ones((2,2,3),int);u=np.array([.5,.5]);w=np.full((2,2,2),1/8)
        a=choose(book,(ks,n,u,w),[dict(source="s",ids=["a","b"])],"relative_active")
        self.assertGreater(a["relative_mi"],0)
if __name__=="__main__":unittest.main(verbosity=2)
