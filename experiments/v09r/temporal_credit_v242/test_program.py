import unittest
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
import arithmetic
from program import TemporalProgram,TemporalMemory,previous,Config,weight_hash,save_model,load_model

HERE=Path(__file__).resolve().parent
torch.set_num_threads(1)


def prefix(net,mode='factor_profile',count=7):
    memory=TemporalMemory(net)
    for i in range(count):
        x=[float((-1)**i),float(i%2),float(i%3-1),.03*i,-.02*i]
        nxt=x.copy(); nxt[1]+=1
        prediction=net(x,[1.,0.],memory,mode)
        memory.observe(str(i),x,i%3,[float(i%2),float(1-i%2)],nxt,i%3!=0,prediction)
    return memory


class Tests(unittest.TestCase):
    @torch.inference_mode()
    def test_01_flat_time_partition_identity_and_decoupling(self):
        net=TemporalProgram(); loss=torch.arange(21,dtype=torch.float32).reshape(1,1,21)/90
        count=torch.ones(7,1,1); time=loss[...,:3]
        full=loss.reshape(1,1,7,3)
        z=torch.exp(-24*(full-full[...,:1,:])).sum(-2)
        flat=(-24*loss).softmax(-1).reshape(1,1,7,3).sum(-2)
        torch.testing.assert_close(flat,(-24*time+z.log()).softmax(-1))
        a=net.factor_allocation(loss,count,time)
        changed=loss.clone(); changed[...,3::3]-=.2
        b=net.factor_allocation(changed,count,time)
        torch.testing.assert_close(a.reshape(1,1,7,3).sum(-2),b.reshape(1,1,7,3).sum(-2))
        self.assertGreater(float((a-b).abs().max()),.01)
        self.assertGreater(float(((-24*changed).softmax(-1).reshape(1,1,7,3).sum(-2)-flat).abs().max()),.01)

    @torch.inference_mode()
    def test_02_normalization_shift_invariance_and_equal_partition(self):
        net=TemporalProgram(); count=torch.tensor([1.,2.,2.,3.,3.,3.,1.]).reshape(7,1,1)
        spatial=torch.arange(7,dtype=torch.float32)[:,None]/60
        temporal=torch.tensor([[.1,.2,.05]])
        losses=(spatial+temporal).reshape(1,1,21)
        a=net.factor_allocation(losses,count,losses[...,:3])
        self.assertTrue(bool((a>0).all())); torch.testing.assert_close(a.sum(-1),torch.ones(1,1))
        torch.testing.assert_close(a,net.factor_allocation(losses+.7,count,losses[...,:3]+.7))
        flat=(-24*losses-count.repeat_interleave(3,dim=0).permute(1,2,0).log()).softmax(-1)
        torch.testing.assert_close(a,flat,atol=3e-7,rtol=3e-6)

    @torch.inference_mode()
    def test_03_actual_score_before_insert(self):
        net=TemporalProgram(); memory=prefix(net,count=3)
        x=[1.,0.,0.,0.,0.]; p=net(x,[1.,0.],memory)
        target=np.array([1.,0.,1.])/np.array([np.sqrt(2),np.sqrt(2),1.])
        score=arithmetic.energy(p['expert_distribution'][:,1].numpy(),memory.atoms[:,[0,1,7]].numpy(),target)[0]
        memory.observe('new',x,1,[1.,0.],[1.,1.,0.,0.,0.],True,p)
        np.testing.assert_allclose(score,memory.outcome_errors[-1].numpy(),atol=2e-6)
        torch.testing.assert_close(memory.profiles[-1],p['profile'][1])
        self.assertEqual(memory.last_outcome_score['forecast_memory_size'],3)

    @torch.inference_mode()
    def test_04_numpy_read_and_bellman_all_modes(self):
        for mode in ('joint_prior_outcome','factor_profile','factor_global'):
            net=TemporalProgram(); memory=prefix(net,mode)
            current=torch.tensor([[1.,0.,0.,.07,-.03]])
            queries=torch.cat((current,memory.live_next)); distances=net.distances(queries,memory.source)
            identity=memory.action
            expected=arithmetic.read(queries.numpy(),memory.rows,
                {'joint':memory.errors.numpy(),'outcome':memory.outcome_errors.numpy()},memory.profiles.numpy(),mode,
                asdict(net.config),dict(time_constants=net.time_constants,error_time_constant=12,eta=24))
            actual=net.read_joint(distances,identity,memory,mode)
            for value,key in zip(actual,('pooled','allocation','losses','counts','distribution','profiles')):
                np.testing.assert_allclose(value.numpy(),expected[key],atol=3e-6,rtol=3e-5)
            p=net(current[0],[1.,0.],memory,mode)
            np.testing.assert_allclose(p['q'].numpy(),arithmetic.bellman(expected,memory.rows,[1.,0.],asdict(net.config)),atol=3e-6)
            if mode=='joint_prior_outcome':
                old=previous.JointContextProgram()(current[0],[1.,0.],memory,mode)
                torch.testing.assert_close(p['q'],old['q'])

    @torch.inference_mode()
    def test_05_global_time_is_shared_but_scopes_remain_conditional(self):
        net=TemporalProgram(); memory=prefix(net,count=10)
        x=torch.tensor([[1.,0.,0.,0.,0.],[-1.,1.,1.,.1,-.05]])
        result=net.read_joint(net.distances(x,memory.source),memory.action,memory,'factor_global')
        allocation=result[1].reshape(2,3,7,3)
        g=torch.exp(-torch.arange(9,-1,-1,dtype=torch.float32)/12); g/=g.sum()
        expected=(-24*(g@memory.outcome_errors[:,:3])).softmax(-1)
        torch.testing.assert_close(allocation.sum(-2),expected.expand(2,3,3))
        conditional=allocation/allocation.sum(-2,keepdim=True)
        self.assertGreater(float((conditional[0]-conditional[1]).abs().max()),1e-5)

    @torch.inference_mode()
    def test_06_freeze_cold_start_and_saved_round_trip(self):
        net=TemporalProgram(); before=weight_hash(net)
        self.assertEqual(before,weight_hash(previous.JointContextProgram()))
        self.assertEqual(sum(p.numel() for p in net.parameters()),1155)
        self.assertFalse(any(p.requires_grad for p in net.parameters()))
        empty=net([1.,0.,0.,0.,0.],[1.,0.],TemporalMemory(net))
        torch.testing.assert_close(empty['probabilities'],torch.full((3,),1/3))
        torch.testing.assert_close(empty['temporal_allocation'],torch.full((3,3),1/3))
        prefix(net); self.assertEqual(before,weight_hash(net))
        save_model(net,HERE/'unit1/program.pt'); self.assertEqual(before,weight_hash(load_model(HERE/'unit1/program.pt')))


if __name__=='__main__': unittest.main(verbosity=2)
