from arena375 import *
def main():
    wr=E/'wiring2';wr.mkdir();c=dict(C);c.update(seed=37500329,lottery=37500347,phases={k:120 for k in C['phases']},starts={k:350000000+j*3800000 for j,k in enumerate(C['phases'])},failures=2,map_tickets=4,test_pairs=3)
    B.setup_cpu();s=Study(0,c,wr);tr=s.wave(0);s.snapshot(s.d/'frozen.npz');_,bl=s.block('blind',0)
    assert tr['opened']==480 and bl['opened']==120
    # A negative practical contrast must be able to reverse a directional prior.
    m=M.Memory();m.fail.A=np.eye(M.D)*10;m.fail.r[1]=5
    xx=np.zeros((8,2,M.D));xx[:,:,0]=1;xx[:,0,1]=1;xx[:,1,1]=-1;m.pairs(xx,-xx[:,:,1],np.ones(8))
    assert m.weights()['gamma'][0]<0 and m.weights()['scope'][1]<0
    save(wr/'exit.json',dict(complete=True,scope='separate wiring, not a research replicate',training=tr,blind=bl))
if __name__=='__main__':main()
