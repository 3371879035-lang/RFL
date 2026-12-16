from types import SimpleNamespace
import unittest,numpy as np
from design import Design,library,inquiry,TERMS

def row(i,ab,y=None):
    o=dict(id=str(i),atoms=list(ab)+[0]*(10-len(ab)))
    if y is not None:o["y"]=y
    return o

class Test(unittest.TestCase):
    def test_aliases_not_counted_twice(self):
        old=[row("a",[0,0],0),row("b",[1,1],2)]
        avail=[row("c",[1,1]),row("d",[0,0])]
        q=Design(old,avail,[(0,-1),(1,-1)])
        self.assertEqual(len(q.rules),2)
        self.assertEqual(len(q.rules[1]),2)
        self.assertEqual(q.score(row("z",[1,0]),unseen=True)["ambiguous_groups"],1)
    def test_integrated_batch_predictive_matches_repeated_updates(self):
        d=[row("a",[0,1],0),row("b",[1,0],2)]
        pool=[row("p",[0,0]),row("q",[0,1]),row("r",[1,0])]
        x=Design(d,pool,[(0,-1),(1,-1)]);w=x.weight.copy()
        v=x.table([("p","q","r")])[0]
        self.assertTrue(np.allclose(v.sum(1),1))
        keep=w @ v[:,17] # (1,2,2).
        acc=1.
        for r,y in zip(pool,(1,2,2)):
            acc*=x.score(r)[y];x.feed(dict(r,y=y))
        self.assertAlmostEqual(keep,acc)
    def test_joint_is_symmetric_over_execution_order(self):
        d=[row("aa",[0,0],0),row("bb",[1,1],2),row("cc",[0,0],1)]
        p=[row("t"+str(i),v) for i,v in enumerate([[0,0],[0,0],[0,1],[1,0],[1,1]])]
        m=Design(d,p,[(0,-1),(1,-1)])
        z=m.info([("t0","t2","t3"),("t3","t0","t2")])
        self.assertAlmostEqual(z[0],z[1])
        j,u=m.select("joint",m.g.keys()-{"aa","bb","cc"},3)
        g,t=m.select("top_individual",m.g.keys()-{"aa","bb","cc"},3)
        self.assertGreaterEqual(u+1e-12,m.info([g])[0])
    def test_conditional_executable_matches_runtime_context(self):
        from chase261 import Conditional
        b=SimpleNamespace(rep=(),identity="base",predictor="unchanged")
        c=Conditional(b,(4,),[0,11],dict(aliases=[[0,-1,3,0,[]],[1,-1,4,1,[]]],branch=0))
        self.assertEqual(c.get((4,0,1)),(0,11))
        self.assertEqual(c.get((4,0,0)),())
        self.assertEqual(c.get((5,0,1)),())
        self.assertEqual(c.base.predictor,"unchanged")
if __name__=="__main__":unittest.main(verbosity=2)
