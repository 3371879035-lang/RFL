import unittest
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
import arithmetic
from program import CombinationProgram,CombinationMemory,previous,weight_hash,save_model,load_model

HERE=Path(__file__).resolve().parent
torch.set_num_threads(1)


def prefix(net,count=7):
    memory=CombinationMemory(net)
    for i in range(count):
        stage=i%2
        x=[float((-1)**(i//2)),float(stage),float(i//2%3-1),.02*i,-.01*i]
        nxt=x.copy();nxt[1]+=1
        p=net(x,[1.,0.],memory,'episode_path')
        memory.observe(str(i),x,i%3,[float(stage),0.],nxt,bool(stage),p)
    return memory


class Tests(unittest.TestCase):
    @torch.inference_mode()
    def test_01_composition_and_original_candidates_unchanged(self):
        net=CombinationProgram();old=previous.TrajectoryProgram();m=prefix(net,4)
        self.assertEqual(tuple(net.masks.shape),(32,5));self.assertEqual(net.experts,96)
        self.assertEqual(len({tuple(x) for x in net.masks.tolist()}),32)
        np.testing.assert_array_equal(net.masks.numpy(),arithmetic.scopes(5))
        x=torch.tensor([[1.,0.,0.,.07,-.04]])
        ds=net.distances(x,m.source);old_ds=old.distances(x,m.source)
        torch.testing.assert_close(ds[:7],old_ds)
        p=net.candidate_distributions(ds,m.action,m,'episode_path')
        po=old.candidate_distributions(old_ds,m.action,m,'episode_path')
        torch.testing.assert_close(p[:21],po)
        torch.testing.assert_close(p.sum(-1),torch.ones_like(p[...,0]))
        # Product is an intersection; mixture of single-coordinate matches is not.
        one=np.exp(-4*np.array([[0.,1.],[1.,0.],[0.,0.]]))
        product=one.prod(-1);mixture=one.mean(-1)
        self.assertTrue(np.all(product[:2]<mixture[:2]));self.assertEqual(product[2],1.)

    @torch.inference_mode()
    def test_02_real_event_credit_and_pending_chronology(self):
        net=CombinationProgram();m=prefix(net,7)
        self.assertEqual(len(m),7);self.assertEqual(len(m.ids),7)
        self.assertEqual(len(m.episode_credits),3);self.assertEqual(len(m.credit_indices),6)
        self.assertEqual(tuple(m.mean_errors.shape),(7,96));self.assertIsNone(m.last_episode_credit)
        torch.testing.assert_close(m.credit_path[0],(m.mean_errors[0]+.95*m.mean_errors[1])/1.95)
        torch.testing.assert_close(m.credit_mass,torch.full((6,),.5))
        self.assertGreater(float(torch.max(m.outcome_errors[2:]-m.outcome_errors[2:,1:2]).abs()),0.)

    @torch.inference_mode()
    def test_03_numpy_read_and_complete_successor_value(self):
        net=CombinationProgram();m=prefix(net,7);x=torch.tensor([[1.,0.,0.,.11,-.03]])
        queries=torch.cat((x,m.live_next));ds=net.distances(queries,m.source)
        errors={'joint':m.errors.numpy(),'outcome':m.outcome_errors.numpy(),'mean':m.mean_errors.numpy()}
        r=arithmetic.read(queries.numpy(),m.rows,errors,m.profiles.numpy(),'combination',asdict(net.config),dict(time_constants=net.time_constants,error_time_constant=12,eta=24))
        for actual,key in zip(net.read_joint(ds,m.action,m,'episode_path'),('pooled','allocation','losses','counts','distribution','profiles')):
            np.testing.assert_allclose(actual.numpy(),r[key],atol=4e-6,rtol=3e-5)
        p=net(x[0],[1.,0.],m,'episode_path')
        np.testing.assert_allclose(p['q'].numpy(),arithmetic.bellman(r,m.rows,[1.,0.],asdict(net.config)),atol=4e-6)

    @torch.inference_mode()
    def test_04_unchanged_neural_parameters_and_reload(self):
        net=CombinationProgram();old=previous.TrajectoryProgram();before=weight_hash(net);prefix(net,5)
        self.assertEqual(before,weight_hash(net))
        self.assertEqual(sum(p.numel() for p in net.parameters()),1155)
        for (name,p),(old_name,op) in zip(net.named_parameters(),old.named_parameters()):
            self.assertEqual(name,old_name);torch.testing.assert_close(p,op,atol=0,rtol=0)
        self.assertFalse(any(p.requires_grad for p in net.parameters()))
        save_model(net,HERE/'unit1/program.pt');self.assertEqual(weight_hash(net),weight_hash(load_model(HERE/'unit1/program.pt')))


if __name__=='__main__': unittest.main(verbosity=2)
