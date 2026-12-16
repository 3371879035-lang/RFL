import unittest
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
import arithmetic
from program import TrajectoryProgram,TrajectoryMemory,previous,weight_hash,save_model,load_model

HERE=Path(__file__).resolve().parent
torch.set_num_threads(1)


def prefix(net,mode='episode_path',count=7):
    memory=TrajectoryMemory(net)
    for i in range(count):
        x=[float((-1)**i),float(i%3),float(i%3-1),.03*i,-.02*i]
        nxt=x.copy(); nxt[1]+=1
        p=net(x,[1.,0.],memory,mode)
        memory.observe(str(i),x,i%3,[float(i%2),float(1-i%2)],nxt,i%3==2,p)
    return memory


class Tests(unittest.TestCase):
    def test_01_convex_trajectory_score_and_no_residual_cancellation(self):
        gamma=.95; length=4
        weights=np.zeros((length,length))
        for t in range(length):
            v=gamma**np.arange(length-t); weights[t,t:]=v/v.sum()
        np.testing.assert_allclose(weights.sum(-1),1)
        episode_coeff=np.ones(length)/length@weights
        self.assertAlmostEqual(float(episode_coeff.sum()),1)
        self.assertTrue(np.all((episode_coeff>=0)&(episode_coeff<=1)))
        residual=np.array([[.3,-.2],[-.3,.2],[.1,.5],[-.2,-.1]])
        path=weights@np.mean(residual*residual,axis=1)
        bound=np.mean((weights@residual)**2,axis=1)
        self.assertTrue(np.all(bound<=path+1e-14))
        self.assertGreater(float(path[0]),float(bound[0]))

    @torch.inference_mode()
    def test_02_pending_is_not_complete_and_terminal_credit_uses_saved_forecasts(self):
        net=TrajectoryProgram(); memory=TrajectoryMemory(net)
        x=[1.,0.,0.,0.,0.]; nxt=[1.,1.,-1.,0.,0.]
        p=net(x,[1.,0.],memory); memory.observe('a',x,0,[0.,0.],nxt,False,p)
        self.assertEqual(len(memory),1); self.assertEqual(len(memory.credit_indices),0)
        old_mean=memory.mean_errors[0].clone(); old_key=memory.profiles[0].clone()
        p2=net(nxt,[1.,0.],memory)
        torch.testing.assert_close(p2['temporal_allocation'],torch.full((3,3),1/3))
        memory.observe('b',nxt,1,[1.,0.],[1.,2.,-1.,0.,0.],True,p2)
        self.assertEqual(len(memory.episode_credits),1)
        torch.testing.assert_close(memory.credit_mass,torch.tensor([.5,.5]))
        torch.testing.assert_close(memory.credit_path[0],(old_mean+.95*memory.mean_errors[1])/1.95)
        torch.testing.assert_close(memory.credit_path[1],memory.mean_errors[1])
        torch.testing.assert_close(memory.mean_errors[0],old_mean); torch.testing.assert_close(memory.profiles[0],old_key)
        self.assertEqual(memory.episode_credits[0]['event_ids'],['a','b'])

    @torch.inference_mode()
    def test_03_single_step_exact_reduction(self):
        old_net=previous.MeanTemporalProgram(); old_memory=previous.MeanMemory(old_net)
        nets=[TrajectoryProgram(),TrajectoryProgram()]
        memories=[TrajectoryMemory(net) for net in nets]
        for i in range(8):
            x=[float((-1)**i),0.,0.,.01*i,-.02*i]; nxt=x.copy(); nxt[1]=1.
            old=old_net(x,[1.,0.],old_memory)
            predictions=[net(x,[1.,0.],m,mode) for net,m,mode in zip(nets,memories,('episode_step','episode_path'))]
            for p in predictions:
                for field in ('q','probabilities','allocation','unknown_mass'):
                    torch.testing.assert_close(p[field],old[field],atol=2e-6,rtol=2e-5)
            old_memory.observe(str(i),x,i%3,[float(i%2),float(1-i%2)],nxt,True,old)
            for memory,p in zip(memories,predictions):
                memory.observe(str(i),x,i%3,[float(i%2),float(1-i%2)],nxt,True,p)
                torch.testing.assert_close(memory.credit_path,memory.mean_errors)
                torch.testing.assert_close(memory.credit_mass,torch.ones(i+1))

    @torch.inference_mode()
    def test_04_numpy_completed_credit_read_and_bellman(self):
        for mode in ('mean_profile','episode_step','episode_path'):
            net=TrajectoryProgram(); memory=prefix(net,mode)
            current=torch.tensor([[1.,0.,0.,.07,-.03]])
            queries=torch.cat((current,memory.live_next)); ds=net.distances(queries,memory.source)
            errors={'joint':memory.errors.numpy(),'outcome':memory.outcome_errors.numpy(),'mean':memory.mean_errors.numpy()}
            expected=arithmetic.read(queries.numpy(),memory.rows,errors,memory.profiles.numpy(),mode,
                asdict(net.config),dict(time_constants=net.time_constants,error_time_constant=12,eta=24))
            for value,key in zip(net.read_joint(ds,memory.action,memory,mode),('pooled','allocation','losses','counts','distribution','profiles')):
                np.testing.assert_allclose(value.numpy(),expected[key],atol=3e-6,rtol=3e-5)
            ids,mass,step,path=arithmetic.complete_credits(memory.rows,memory.mean_errors.numpy(),.95)
            np.testing.assert_array_equal(ids,memory.credit_indices.numpy())
            np.testing.assert_allclose(mass,memory.credit_mass.numpy(),atol=1e-7)
            np.testing.assert_allclose(path,memory.credit_path.numpy(),atol=1e-7)
            p=net(current[0],[1.,0.],memory,mode)
            np.testing.assert_allclose(p['q'].numpy(),arithmetic.bellman(expected,memory.rows,[1.,0.],asdict(net.config)),atol=3e-6)

    @torch.inference_mode()
    def test_05_same_history_changes_time_not_scope_or_factual_distribution(self):
        net=TrajectoryProgram(); memory=prefix(net)
        ds=net.distances(torch.tensor([[1.,0.,0.,0.,0.]]),memory.source)
        a=net.read_joint(ds,memory.action,memory,'episode_step')
        b=net.read_joint(ds,memory.action,memory,'episode_path')
        torch.testing.assert_close(a[4],b[4]); torch.testing.assert_close(a[2],b[2])
        aa=a[1].reshape(1,3,7,3); bb=b[1].reshape(1,3,7,3)
        torch.testing.assert_close(aa/aa.sum(-2,keepdim=True),bb/bb.sum(-2,keepdim=True),atol=2e-6,rtol=2e-5)
        self.assertGreater(float((aa.sum(-2)-bb.sum(-2)).abs().max()),1e-4)
        self.assertEqual(len(memory.episode_credits),2); self.assertEqual(len(memory.credit_indices),6)
        self.assertEqual(len(memory),7)

    @torch.inference_mode()
    def test_06_frozen_parameters_and_round_trip(self):
        net=TrajectoryProgram(); before=weight_hash(net); prefix(net)
        self.assertEqual(before,weight_hash(previous.MeanTemporalProgram()))
        self.assertEqual(before,weight_hash(net)); self.assertEqual(sum(p.numel() for p in net.parameters()),1155)
        self.assertFalse(any(p.requires_grad for p in net.parameters()))
        save_model(net,HERE/'unit1/program.pt'); self.assertEqual(before,weight_hash(load_model(HERE/'unit1/program.pt')))


if __name__=='__main__': unittest.main(verbosity=2)
