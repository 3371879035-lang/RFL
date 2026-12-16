from types import SimpleNamespace
import unittest
import numpy as np
from observe import NAMES,DIR,setup,public_values,unpack,proposals,run

def item(id,coarse,seen,y):
    x=[coarse]*10+[seen]+[0]*(len(NAMES)-1)
    return dict(id=id,atoms=x,y=y,delta=[y-1])
class Study(unittest.TestCase):
    @classmethod
    def setUpClass(cls):setup(DIR)
    def test_raw_sensor_round_trip(self):
        image=np.zeros((5,21,21),np.uint8);image[0,9,10]=1;image[3,10,8]=1
        ob=SimpleNamespace(image=image,scalar=np.zeros(32),hero=(10,10))
        frame=dict(atoms=[1]*10,go=[0,10])
        v,r=public_values(ob,frame,[(9,10),(10,10)],2,True)
        self.assertEqual(v[10:],unpack(r))
        self.assertEqual(sum(v[10:22]),1)
        self.assertEqual(v[10],1)
        self.assertEqual(v[-1],2)
    def test_same_coarse_requires_actual_conflicting_outcomes(self):
        a,b=item("a",0,1,0),item("b",1,2,2)
        self.assertTrue(proposals([a,b],set(),3,False))
        self.assertFalse(proposals([a,b],set(),3,True))
        b=item("b",0,2,2)
        q=proposals([a,b],set(),3,True)[0]
        self.assertEqual(q["column"],10)
        self.assertEqual(q["midpoint"],3)
        self.assertEqual(q["witness"],["a","b"])
    def test_open_only_after_yoked_actual_facts(self):
        a,b=item("a",0,1,0),item("b",0,3,2)
        o=item("c",0,0,0);p=item("d",0,4,2)
        menu=[dict(id=f["id"],atoms=f["atoms"]) for f in (o,p)]
        replay=[dict(fact=f) for f in (o,p)]
        def never(k):raise AssertionError(k)
        s,_=run([a,b],menu,never,2,"question_yoked",replay)
        self.assertEqual([x["fact"] for x in s["journal"]],[o,p])
        self.assertTrue(s["opened"])
        c,_=run([a,b],menu,never,2,"coarse_yoked",replay)
        self.assertFalse(c["opened"])
    def test_no_sensor_when_new_reading_cannot_split_conflict(self):
        self.assertFalse(proposals([item("a",0,4,0),item("b",0,4,2)],set(),12,True))
if __name__=="__main__":unittest.main(verbosity=2)
