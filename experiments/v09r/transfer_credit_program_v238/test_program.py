"""Six directed tests of the new mathematics; no old experiment is rerun."""
from pathlib import Path
import unittest
import numpy as np
import torch
from program import TransferProgram,TransferMemory,weight_hash,save_model,load_model

HERE=Path(__file__).resolve().parent
torch.set_num_threads(1)


def prefix(net,count=6):
    mem=TransferMemory(net)
    for i in range(count):
        x=[(-1.)**i,float(i%2),float(i%3-1),i*.03,-i*.02]
        a=i%3; y=[float(i%2),float(1-i%2)]
        nxt=[x[0],x[1]+1,x[2],x[3],x[4]]
        p=net(x,[1,0],mem)
        mem.observe(str(i),x,a,y,nxt,i%3!=0,p)
    return mem


def numpy_read(net,mem,queries,mode):
    n=len(mem); masks=net.masks.numpy(); actions=mem.action.numpy(); atoms=mem.atoms.numpy()[1:]
    sources=mem.source.numpy()
    d=np.einsum('qnd,sd->sqn',np.abs(queries[:,None]-sources[None]),masks)*4.
    ages=np.arange(n-1,-1,-1); tau=np.tile([4.,32.,128.],7)
    kernels=np.exp(-np.repeat(d,3,axis=0)-ages[None,None,:]/tau[:,None,None])
    den=kernels@actions+.1
    means=np.einsum('kqn,na,nd->qakd',kernels,actions,atoms)/den.transpose(1,2,0)[...,None]
    profiles=(means-means[:,:,1:2]).reshape(len(queries),3,-1)
    g=np.exp(-ages/12.)[None,None]
    keys=mem.profiles.numpy()
    if mode=='profile_unlinked': keys=np.roll(keys,1,0)
    pd=np.abs(profiles[:,:,None]-keys[None,None]).sum(-1)*4/21
    h=g*np.exp(-pd)*actions.T[None]
    remainder=g-h; b=h+remainder/(1+remainder.sum(-1,keepdims=True))
    weights=b/b.sum(-1,keepdims=True)
    if mode=='global_credit': weights=np.broadcast_to(g/g.sum(),weights.shape)
    errors=mem.errors.numpy(); losses=weights@(errors-errors[:,1:2])
    if mode=='credit_off': losses=np.zeros_like(losses)
    counts=np.stack([((d[:,None]==d[None,:]) | (actions[:,a]==0)[None,None,None]).all(-1).sum(0) for a in range(3)],-1)
    logits=-24*losses-np.repeat(np.log(counts),3,axis=0).transpose(1,2,0)
    logits-=logits.max(-1,keepdims=True); alloc=np.exp(logits); alloc/=alloc.sum(-1,keepdims=True)
    pooled=np.einsum('kqn,kqa->qan',kernels,alloc.transpose(2,0,1)/den)*actions.T[None]
    return pooled,alloc,losses,weights,profiles


class ProgramTests(unittest.TestCase):
    @torch.inference_mode()
    def test_01_contrast_and_common_score_shift(self):
        net=TransferProgram()
        means=torch.arange(3*21*8,dtype=torch.float32).reshape(3,21,8)/16
        self.assertTrue(torch.equal(net.profile(means),(means-means[:,1:2]).flatten(1)))
        offset=torch.arange(8,dtype=torch.float32)[None,None]
        self.assertTrue(torch.equal(net.profile(means),net.profile(means+offset)))
        scores=torch.arange(63,dtype=torch.float64).reshape(3,21)/63
        a=(-24*scores).softmax(-1)
        b=(-24*(scores-scores[:,1:2])).softmax(-1)
        torch.testing.assert_close(a,b,atol=1e-14,rtol=1e-14)

    @torch.inference_mode()
    def test_02_pre_event_storage_once_and_fixed_weights(self):
        net=TransferProgram(); before=weight_hash(net); mem=prefix(net,3)
        x=[1.,0.,0.,0.,0.]; p=net(x,[1,0],mem)
        saved=p['profile'][1].clone(); previous=mem.profiles.clone()
        args=('new',x,1,[1.,0.],[1.,1.,0.,0.,0.],True,p)
        self.assertTrue(mem.observe(*args))
        torch.testing.assert_close(mem.profiles[-1],saved)
        torch.testing.assert_close(mem.profiles[:-1],previous)
        self.assertFalse(mem.observe(*args)); self.assertEqual(len(mem),4)
        self.assertEqual(mem.last_score['forecast_memory_size'],3)
        self.assertEqual(before,weight_hash(net)); self.assertFalse(any(p.requires_grad for p in net.parameters()))

    @torch.inference_mode()
    def test_03_actual_score_can_raise_or_lower_reference_weight(self):
        net=TransferProgram(); mem=TransferMemory(net); x=[0.]*5
        p=net(x,[1,0],mem); mem.observe('one',x,0,[1.,0.],x,True,p)
        # Algebraic score example: correct point mass, half mixture, wrong point mass.
        atoms=torch.tensor([[0.],[1.]])
        pair=torch.tensor([[0.,1.],[1.,0.]])
        distributions=torch.full((21,2),.5); distributions[0]=torch.tensor([0.,1.]); distributions[2]=torch.tensor([1.,0.])
        score,_,_=net.energy(distributions,atoms,pair,torch.tensor([1.]))
        mem.errors=score[None]
        r=net(x,[1,0],mem); off=net(x,[1,0],mem,'credit_off')
        self.assertLess(float(r['loss_state'][0,0]),0)
        self.assertGreater(float(r['loss_state'][0,2]),0)
        self.assertGreater(float(r['allocation'][0,0]),float(r['allocation'][0,1]))
        self.assertGreater(float(r['allocation'][0,1]),float(r['allocation'][0,2]))
        torch.testing.assert_close(off['allocation'],torch.full((3,21),1/21))

    @torch.inference_mode()
    def test_04_linked_and_unlinked_retrieval(self):
        net=TransferProgram(); mem=prefix(net); x=np.array([[1.,0.,0.,.1,.1]],np.float32)
        old_errors=mem.errors.clone(); old_profiles=mem.profiles.clone()
        for mode in ('profile_transfer','profile_unlinked','global_credit'):
            _,_,_,expected,profiles=numpy_read(net,mem,x,mode)
            actual=net.credit_weights(torch.tensor(profiles,dtype=torch.float32),mem.action,mem,mode)
            np.testing.assert_allclose(actual.numpy(),expected,atol=2e-6,rtol=2e-5)
        self.assertFalse(np.allclose(numpy_read(net,mem,x,'profile_transfer')[3],numpy_read(net,mem,x,'profile_unlinked')[3]))
        torch.testing.assert_close(old_errors,mem.errors); torch.testing.assert_close(old_profiles,mem.profiles)

    @torch.inference_mode()
    def test_05_query_and_successor_forward_independent_arithmetic(self):
        net=TransferProgram(); mem=prefix(net); x=torch.tensor([[1.,0.,0.,.1,.1]])
        queries=torch.cat((x,mem.live_next)); distances=net.distances(queries,mem.source)
        for mode in ('profile_transfer','profile_unlinked','global_credit','credit_off'):
            actual=net.read(distances,mem.action,mem,mode)
            pooled,alloc,losses,_,profiles=numpy_read(net,mem,queries.numpy(),mode)
            for a,b in zip(actual[:3],(pooled,alloc,losses)):
                np.testing.assert_allclose(a.numpy(),b,atol=3e-6,rtol=3e-5)
            result=net(x[0],[1,0],mem,mode)
            np.testing.assert_allclose(result['profile'].numpy(),profiles[0],atol=2e-6)
            reward=mem.feedback.numpy()[:,0]; value=reward.copy(); live=mem.live_indices.numpy()
            for _ in range(3):
                value_new=reward.copy(); value_new[live]=reward[live]+.95*(pooled[1:]@value).max(-1); value=value_new
            np.testing.assert_allclose(result['q'].numpy(),pooled[0]@value,atol=3e-6)

    @torch.inference_mode()
    def test_06_empty_and_written_model_round_trip(self):
        net=TransferProgram(); mem=TransferMemory(net); p=net([0.]*5,[1,0],mem)
        self.assertEqual(tuple(p['profile'].shape),(3,168))
        self.assertEqual(int(torch.count_nonzero(p['profile'])),0)
        torch.testing.assert_close(p['probabilities'],torch.full((3,),1/3))
        path=HERE/'unit1/program.pt'; save_model(net,path); loaded=load_model(path)
        self.assertEqual(weight_hash(net),weight_hash(loaded))
        self.assertEqual(sum(p.numel() for p in net.parameters()),1155)


if __name__=='__main__':
    unittest.main(verbosity=2)
