import unittest
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
import arithmetic
from program import MeanTemporalProgram,MeanMemory,previous,weight_hash,save_model,load_model

HERE=Path(__file__).resolve().parent
torch.set_num_threads(1)


def prefix(net,mode='mean_profile',count=7):
    memory=MeanMemory(net)
    for i in range(count):
        x=[float((-1)**i),float(i%2),float(i%3-1),.03*i,-.02*i]
        nxt=x.copy(); nxt[1]+=1
        p=net(x,[1.,0.],memory,mode)
        memory.observe(str(i),x,i%3,[float(i%2),float(1-i%2)],nxt,i%3!=0,p)
    return memory


class Tests(unittest.TestCase):
    def test_01_energy_identity_and_rank_reversal(self):
        atoms=np.array([[0,0,0],[1/np.sqrt(2),0,1],[0,1/np.sqrt(2),1]])
        probability=np.array([[.2,.8,0],[0,.79,.21],[.3,.4,.3]])
        mse=((probability[:,1:]-[1,0])**2).mean(-1)
        score=arithmetic.energy(probability,atoms,atoms[1])[0]
        np.testing.assert_allclose(score,mse+(np.sqrt(1.5)-.5)*probability[:,0]**2,atol=1e-12)
        self.assertLess(mse[0],mse[1]); self.assertGreater(score[0],score[1])
        self.assertLess((probability[0,1]-1)**2,(probability[1,1]-1)**2)

    def test_02_linear_goal_error_bound(self):
        error=np.array([[.2,-.3],[-.7,.1],[0,.4]])
        goal=np.array([.6,.8])
        projected=(error@goal)**2; bound=np.sum(goal*goal)*2*np.mean(error*error,axis=-1)
        self.assertTrue(np.all(projected<=bound+1e-14))

    @torch.inference_mode()
    def test_03_mean_score_is_pre_event(self):
        net=MeanTemporalProgram(); memory=prefix(net,count=3)
        x=[1.,0.,0.,0.,0.]; p=net(x,[1.,0.],memory)
        means=p['expert_distribution'][:,1,1:]@memory.feedback
        expected=(means-torch.tensor([1.,0.])).square().mean(-1)
        memory.observe('new',x,1,[1.,0.],[1.,1.,0.,0.,0.],True,p)
        torch.testing.assert_close(memory.mean_errors[-1],expected,atol=2e-6,rtol=2e-5)
        self.assertEqual(memory.last_mean_score['forecast_memory_size'],3)

    @torch.inference_mode()
    def test_04_numpy_full_read_and_bellman(self):
        for mode in ('joint_prior_outcome','factor_profile','mean_profile'):
            net=MeanTemporalProgram(); memory=prefix(net,mode)
            current=torch.tensor([[1.,0.,0.,.07,-.03]])
            queries=torch.cat((current,memory.live_next)); distances=net.distances(queries,memory.source)
            expected=arithmetic.read(queries.numpy(),memory.rows,
                {'joint':memory.errors.numpy(),'outcome':memory.outcome_errors.numpy(),'mean':memory.mean_errors.numpy()},
                memory.profiles.numpy(),mode,asdict(net.config),dict(time_constants=net.time_constants,error_time_constant=12,eta=24))
            actual=net.read_joint(distances,memory.action,memory,mode)
            for value,key in zip(actual,('pooled','allocation','losses','counts','distribution','profiles')):
                np.testing.assert_allclose(value.numpy(),expected[key],atol=3e-6,rtol=3e-5)
            p=net(current[0],[1.,0.],memory,mode)
            np.testing.assert_allclose(p['q'].numpy(),arithmetic.bellman(expected,memory.rows,[1.,0.],asdict(net.config)),atol=3e-6)

    @torch.inference_mode()
    def test_05_only_time_credit_changes_at_same_history(self):
        net=MeanTemporalProgram(); memory=prefix(net,count=10)
        x=torch.tensor([[1.,0.,0.,0.,0.],[-1.,1.,1.,.1,-.05]])
        ds=net.distances(x,memory.source)
        old=net.read_joint(ds,memory.action,memory,'factor_profile')
        new=net.read_joint(ds,memory.action,memory,'mean_profile')
        torch.testing.assert_close(old[4],new[4]); torch.testing.assert_close(old[2],new[2])
        a=old[1].reshape(2,3,7,3); b=new[1].reshape(2,3,7,3)
        torch.testing.assert_close(a/a.sum(-2,keepdim=True),b/b.sum(-2,keepdim=True),atol=2e-6,rtol=2e-5)
        self.assertGreater(float((a.sum(-2)-b.sum(-2)).abs().max()),1e-4)

    @torch.inference_mode()
    def test_06_frozen_parameters_and_roundtrip(self):
        net=MeanTemporalProgram(); before=weight_hash(net); prefix(net)
        self.assertEqual(before,weight_hash(previous.TemporalProgram()))
        self.assertEqual(before,weight_hash(net)); self.assertEqual(sum(p.numel() for p in net.parameters()),1155)
        self.assertFalse(any(p.requires_grad for p in net.parameters()))
        save_model(net,HERE/'unit1/program.pt'); self.assertEqual(before,weight_hash(load_model(HERE/'unit1/program.pt')))


if __name__=='__main__': unittest.main(verbosity=2)
