from dataclasses import asdict
from pathlib import Path
import unittest
import numpy as np
import torch
from program import JointContextProgram,JointMemory,previous,flat_control,weight_hash,save_model,load_model
import arithmetic

HERE=Path(__file__).resolve().parent
torch.set_num_threads(1)


def prefix(net,mode='joint_prior_outcome',count=6):
    mem=JointMemory(net)
    for i in range(count):
        x=[(-1.)**i,float(i%2),float(i%3-1),i*.03,-i*.02]
        nxt=[x[0],x[1]+1,x[2],x[3],x[4]]
        p=net(x,[1.,0.],mem,mode)
        mem.observe(str(i),x,i%3,[float(i%2),float(1-i%2)],nxt,i%3!=0,p)
    return mem


class Tests(unittest.TestCase):
    @torch.inference_mode()
    def test_01_probability_conservation_no_duplicate_mass_and_base_identity(self):
        net=JointContextProgram(); mem=prefix(net); q=torch.tensor([[1.,0.,0.,.1,.1],[-1.,1.,0.,.2,0.]])
        d=net.distances(q,mem.source); p=net.candidate_distributions(d,mem.action,mem,'joint_prior_outcome')
        flat=net.candidate_distributions(d,mem.action,mem,'flat_joint')
        torch.testing.assert_close(p.sum(-1),torch.ones_like(p[...,0]),atol=2e-6,rtol=2e-6)
        self.assertGreaterEqual(float(p.min()),0)
        torch.testing.assert_close(p[:3],flat[:3],atol=2e-6,rtol=2e-6)
        ages=torch.arange(len(mem)-1,-1,-1,dtype=torch.float32)[:,None]
        g=torch.exp(-net.age(ages).T)[:,None]
        dm=(torch.exp(-d[0])[None]*g)@mem.action
        mass=p[...,1:]*(dm+.1)[...,None]
        self.assertLessEqual(float((mass-g[:,:,None]*mem.action.T[None,None]).max()),2e-6)

    @torch.inference_mode()
    def test_02_joint_fact_corrects_conflicting_coarse_prior(self):
        net=JointContextProgram(); mem=JointMemory(net)
        for i in range(9):
            x=[-1.,0.,0.,0.,0.] if i<8 else [1.,0.,0.,0.,0.]
            y=[0.,1.] if i<8 else [1.,0.]
            p=net(x,[1.,0.],mem); mem.observe(str(i),x,0,y,x,True,p)
        d=net.distances(torch.tensor([[1.,0.,0.,0.,0.]]),mem.source)
        h=net.candidate_distributions(d,mem.action,mem,'joint_prior_outcome')
        f=net.candidate_distributions(d,mem.action,mem,'flat_outcome')
        # Scope none, age32: same historical bank, different composition only.
        self.assertGreater(float(h[4,0,0,-1]),.90)
        self.assertLess(float(f[4,0,0,-1]),.20)

    @torch.inference_mode()
    def test_03_actual_errors_and_profile_are_pre_event(self):
        net=JointContextProgram(); mem=prefix(net,count=3); x=[1.,0.,0.,0.,0.]
        p=net(x,[1.,0.],mem); atoms=mem.atoms.numpy().copy(); key=p['profile'][1].clone()
        actual=np.array([1.,0.,1.,1.,0.,0.,0.,1.])*np.array([1/np.sqrt(2)]*2+[1/np.sqrt(5)]*5+[1.])
        err=arithmetic.energy(p['expert_distribution'][:,1].numpy(),atoms,actual)[0]
        mem.observe('new',x,1,[1.,0.],[1.,1.,0.,0.,0.],True,p)
        np.testing.assert_allclose(mem.errors[-1].numpy(),err,atol=2e-6)
        torch.testing.assert_close(mem.profiles[-1],key,atol=0,rtol=0)
        self.assertEqual(mem.last_score['forecast_memory_size'],3)

    @torch.inference_mode()
    def test_04_equivalent_prior_classes_match_new_definition(self):
        net=JointContextProgram(); mem=JointMemory(net); x=[-1.,0.,0.,0.,0.]
        p=net(x,[1.,0.],mem); mem.observe('one',x,0,[1.,0.],x,True,p)
        d=net.distances(torch.tensor([[1.,0.,0.,0.,0.]]),mem.source)
        old=net.multiplicities(d,mem.action,'flat_joint'); new=net.multiplicities(d,mem.action,'joint_prior_joint')
        self.assertEqual(float(old[0,0,0]),2.); self.assertEqual(float(new[0,0,0]),1.)
        exact=net.multiplicities(net.distances(mem.source,mem.source),mem.action,'joint_prior_joint')
        self.assertTrue(torch.all(exact==7))

    @torch.inference_mode()
    def test_05_numpy_forward_and_unchanged_flat_controls(self):
        net=JointContextProgram(); c=asdict(net.config)
        ad=dict(time_constants=net.time_constants,error_time_constant=net.error_time_constant,eta=net.eta)
        for mode in ('flat_joint','flat_outcome','full_outcome','joint_prior_joint','joint_prior_outcome'):
            mem=prefix(net,mode); x=torch.tensor([[1.,0.,0.,.1,.1]])
            queries=torch.cat((x,mem.live_next)); errors=dict(joint=mem.errors.numpy(),outcome=mem.outcome_errors.numpy())
            expected=arithmetic.read(queries.numpy(),mem.rows,errors,mem.profiles.numpy(),mode,c,ad)
            actual=net.read_joint(net.distances(queries,mem.source),mem.action,mem,mode)
            for value,key in zip(actual,('pooled','allocation','losses','counts','distribution','profiles')):
                np.testing.assert_allclose(value.numpy(),expected[key],atol=3e-6,rtol=3e-5)
            p=net(x[0],[1.,0.],mem,mode)
            np.testing.assert_allclose(p['q'].numpy(),arithmetic.bellman(expected,mem.rows,[1.,0.],c),atol=3e-6)
            if mode=='flat_joint':
                old=previous.TransferProgram()(x[0],[1.,0.],mem)
                torch.testing.assert_close(p['q'],old['q'],atol=3e-6,rtol=3e-5)

    @torch.inference_mode()
    def test_06_parameter_freeze_and_saved_round_trip(self):
        net=JointContextProgram(); before=weight_hash(net); prefix(net)
        self.assertEqual(before,weight_hash(net)); self.assertEqual(sum(p.numel() for p in net.parameters()),1155)
        self.assertFalse(any(p.requires_grad for p in net.parameters()))
        save_model(net,HERE/'unit1/program.pt'); self.assertEqual(before,weight_hash(load_model(HERE/'unit1/program.pt')))


if __name__=='__main__': unittest.main(verbosity=2)
