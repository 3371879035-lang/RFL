import gzip,json,unittest
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
import arithmetic
from program_canonical import CombinationProgram,CombinationMemory,weight_hash

HERE=Path(__file__).resolve().parent
torch.set_num_threads(1)


class TestCanonical(unittest.TestCase):
    @torch.inference_mode()
    def test_observed_equal_scopes_batch_invariance_and_full_q(self):
        with gzip.open(HERE/'run1/delayed_1009/v245_combination.jsonl.gz','rt',encoding='utf-8') as f:
            rows=[json.loads(next(f)) for _ in range(12)]
        net=CombinationProgram();m=CombinationMemory(net);before=weight_hash(net)
        for r in rows[:11]:
            e=r['event'];p=net(e['source'],r['goal'],m,'episode_path')
            m.observe(e['id'],e['source'],e['action'],e['feedback'],e['next'],e['terminal'],p)
        x=torch.tensor([rows[11]['event']['source']]);queries=torch.cat((x,m.live_next))
        ds=net.distances(queries,m.source)
        by_query=torch.cat([net.distances(q[None],m.source) for q in queries],1)
        by_column=torch.cat([net.distances(queries,s[None]) for s in m.source],-1)
        torch.testing.assert_close(ds,by_query,atol=0,rtol=0);torch.testing.assert_close(ds,by_column,atol=0,rtol=0)
        counts=net.multiplicities(ds,m.action,'episode_path')
        self.assertEqual(float(counts[26,0,0]),2.);self.assertEqual(float(counts[31,0,0]),2.)
        errors={'joint':m.errors.numpy(),'outcome':m.outcome_errors.numpy(),'mean':m.mean_errors.numpy()}
        r=arithmetic.read(queries.numpy(),m.rows,errors,m.profiles.numpy(),'combination',asdict(net.config),dict(time_constants=net.time_constants,error_time_constant=12,eta=24))
        for actual,key in zip(net.read_joint(ds,m.action,m,'episode_path'),('pooled','allocation','losses','counts','distribution','profiles')):
            np.testing.assert_allclose(actual.numpy(),r[key],atol=4e-6,rtol=3e-5)
        p=net(x[0],[1.,0.],m,'episode_path')
        np.testing.assert_allclose(p['q'].numpy(),arithmetic.bellman(r,m.rows,[1.,0.],asdict(net.config)),atol=4e-6)
        self.assertEqual(weight_hash(net),before);self.assertEqual(len(m),11)


if __name__=='__main__':unittest.main(verbosity=2)
