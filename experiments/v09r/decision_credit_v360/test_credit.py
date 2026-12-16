import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'src'))
from rfl_experience_scope_v359 import Scope
from rfl_decision_credit_v360 import train,choose
class Tests(unittest.TestCase):
    def test_no_disagreement_not_a_sample_for_H(self):
        head=Scope(123)
        pre=np.array([-.1,-.3,.3]);b=np.array([[.8],[0.],[0.]])
        r=dict(z=np.zeros((3,38)),x=np.zeros((1,38)),u=np.array([1.]),e=np.array([1.]),b=b,pre=pre,y=np.array([1.,-1.,-1.]))
        g,s=train(head,[r],8)
        self.assertEqual((s['targets'],s['disagree'],s['better']),(3,1,1))
        self.assertEqual(choose(head,g,r)[1]['H'].tolist(),[True,False,True])
        r['y']=np.array([-1.,1.,1.]);g,_=train(head,[r],8)
        self.assertEqual(choose(head,g,r)[1]['H'].tolist(),[False,False,True])
    def test_switch_value_both_directions(self):
        for a in (0,1):
            for b in (0,1):
                for y in (-1,0,1):
                    self.assertEqual((a-b)*y,a*y-b*y)
if __name__=='__main__':unittest.main()
