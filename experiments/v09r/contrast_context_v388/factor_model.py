"""Learning which experiment to do next, not the game score. Targets only from actually completed paired interventions."""
import numpy as np
from scipy.linalg import solve
def design(o,original_action,sgbit,card,a,g):
    # Public factual prefix at replay planning time. No changed-route observation or future outcome.
    orig=np.asarray(o,int);return np.r_[1.,orig[1:8]/6,(orig[8]&1)>0,(orig[8]&2)>0,np.eye(4)[orig[9]],np.eye(4)[original_action],np.eye(4)[a],g==1,float(sgbit),np.eye(38)[card['f']],np.sign(card['sg']),card['cut']/6]
class ExperimentChoice:
    def __init__(self,lam):self.X=[[] for _ in range(4)];self.Y=[[] for _ in range(4)];self.lam=lam;self.W=None
    def see(self,x,a,flipped,informative):
        self.X[a].append(x);self.Y[a].append((int(informative),int(flipped)))
    def fit(self,width):
        self.W=np.zeros((4,width,2));means=np.mean([row for ys in self.Y for row in ys],axis=0) if any(self.Y) else np.zeros(2)
        for a in range(4):
            self.W[a,0]=means
            if not self.Y[a]:continue
            x=np.stack(self.X[a]);y=np.array(self.Y[a],float)
            self.W[a]+=solve(self.lam*np.eye(width)+x.T@x,x.T@(y-means),assume_a='pos',check_finite=False)
    def offer(self,x,nom,lot):
        v=np.stack([x@w for w in self.W]).clip(0,1);a=max((j for j in range(4) if j!=nom),key=lambda j:(v[j,0],v[j,1],lot[j]));return a,v
