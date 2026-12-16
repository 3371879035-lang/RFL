import unittest
import numpy as np
from learner import EvidenceNet,Space,Learner,Program,refine_masks,select_parts,whole_verdict,FULL,PLAN,EXEC
from relay import Relay
class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.net=EvidenceNet()
    def test_hitting_proof_independent_minimal_sets(self):
        rng=np.random.default_rng(25605)
        for n in range(2,15):
            xs=rng.permutation(16)[:n];d={int(x):(int(rng.integers(5)),i) for i,x in enumerate(xs)}
            masks,t=refine_masks(d);good=[]
            for m in range(16):
                groups={}
                for x,(r,e) in d.items():groups.setdefault(x&m,set()).add(r)
                if all(len(v)==1 for v in groups.values()):good.append(m)
            self.assertEqual(set(masks),{m for m in good if not any(u!=m and u&m==u for u in good)})
    def test_frozen_network_reads_formed_not_authored_values(self):
        d={x:(v,x) for x,v in enumerate([3,1,0,4,2,0,1,3])}
        z=Space("grow",self.net,d,[]);self.assertEqual(z.kind,"built");self.assertEqual(z.codes,(7,))
        out,rec=z.compile(self.net,[0]*16,.73)
        self.assertEqual(out[:8],tuple(k[0] for k in d.values()));self.assertEqual(out[:8],out[8:])
        self.assertEqual(len(rec["rows"]),8);self.assertFalse(any(p.requires_grad for p in self.net.parameters()))
    def test_inseparable_observation_not_new_sensor(self):
        ag=Learner(self.net,range(12),"grow");env=Relay([0]*16,[0]*16)
        for b in [0,1,1,1]:
            env.p[3]=b;ag.see(env.deliver(3,2,PLAN,(2,0)))
        z=ag.space(0);self.assertEqual(z.block,[3]);self.assertFalse(z.cells);self.assertEqual(z.m,0);self.assertTrue((z.pred[:,3]==-1).all())
    def test_partial_program_is_not_joint_proposal(self):
        p=tuple([1,1]+[0]*14);e=tuple([4,0]+[0]*14);z=(0,)*16
        env=Relay(p,e);base=Program((z,z));prop=Program((p,p))
        def run(x,b):
            return [(env.deliver(x,2,s,base.commands(x)),env.deliver(x,2,s,b.commands(x))) for s in (FULL,PLAN,EXEC)]
        q,why=select_parts(base,prop,run(1,prop))
        self.assertNotEqual(q,base);self.assertNotEqual(q,prop);self.assertEqual(why,["supported","contradicted"])
        actual=run(0,q);self.assertFalse(actual[0][0].failed);self.assertTrue(actual[0][1].failed)
        self.assertEqual(whole_verdict(base,q,actual)[0],"counterexample")
        correct=Program((p,e));both=run(0,correct)
        self.assertTrue(not both[0][0].failed and not both[0][1].failed)
        self.assertEqual(whole_verdict(base,correct,both)[0],"supported")
if __name__=="__main__":unittest.main(verbosity=2)
