import numpy as np
from actor413 import features
def encode(trace,goal,opts,q,s,o,v):
 obs=np.array([row[0][:9] for row in trace],float);a=np.asarray(opts,int);t,b,c=a.T;B=np.eye(4)[b];C=np.eye(4)[c];n=len(obs)
 # The ordinary trajectory is complete and observable when the new question is proposed.
 x=np.column_stack((np.ones(len(a)),np.full(len(a),float(goal!=1)),t/max(1,n-1),t/16,np.full(len(a),n/20),B,C,(B[:,:,None]*C[:,None,:]).reshape(len(a),-1),np.tanh(obs[t,1:]/4),np.tanh((obs[t]-obs[t-1])[:,1:]/3)))
 return features(x,a,goal,q,s,o,v)

