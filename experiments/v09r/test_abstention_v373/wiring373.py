from run373 import *
def math():
    rng=np.random.default_rng(3711);z=rng.normal(size=(10,5));b=rng.random(10);m0=rng.uniform(-.2,.2,10);den=np.ones(10,bool);mem=alg.RevisableGate(5,3,8,5)
    sw=np.ones(10,bool);d=rng.choice([-1.,0.,1.],10);mem.learn(z,m0,sw,d);v,red=alg.test_scores(z,m0,b,den,mem,.025)
    for j in range(10):
        mu=m0+z@mem.w;dm=np.clip(mu[j],-1,1);rho=max(mem.rho,abs(dm));p=[(rho-dm)/2,1-rho,(rho+dm)/2];ix=np.arange(10)!=j;value=0.
        for y,py in zip([-1,0,1],p):
            w=np.linalg.solve(mem.A+np.outer(z[j],z[j]),mem.r+z[j]*(y-m0[j]));v1=b*np.clip(m0+z@w,-1,1)-.025;v0=b*np.clip(mu,-1,1)-.025
            value+=float(py*np.mean((np.maximum(v1,0)-(v0>0)*v1)[ix]))
        assert abs(v[j]-b[j]*value)<1e-11
    assert not alg.test_scores(z,m0,0*b,den,mem,.025)[0].any()
def main():
    math();path=E/'wiring1';path.mkdir();cfg=dict(C,seed=37391297,starts={k:250000000+4000000*j for j,k in enumerate(C['phases'])},phases=dict(field=72,practice=360,trial=120,blind=120),blind_panels=1)
    B.setup_cpu();s=Life(0,path,cfg);d=s.wave(0);f=s.blind(1);save(path/'exit.json',dict(complete=True,waves=1,training=d,blind=f))
if __name__=='__main__':main()
