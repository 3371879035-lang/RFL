"""Portable map from a public pending-memory state to test values and falsifiable forecasts."""
import numpy as np
from card416 import state
def sm(x):
 t=np.exp(x-x.max(-1,keepdims=True));return t/t.sum(-1,keepdims=True)
class TestValue:
 def __init__(self,path):
  with np.load(path,allow_pickle=False) as d:self.w={n:d[n] for n in d.files}
 def forward(self,S):
  w=self.w;h=np.tanh(((S-w['mean'])/w['scale'])@w['aw']+w['ab']);h=np.tanh(h@w['bw']+w['bb']);out=h@w['cw']+w['cb']
  pr=1/(1+np.exp(-np.clip(out[:,21:24],-50,50)));g=pr*4*np.tanh(out[:,24:27]);y=sm(out[:,16:21]);return dict(g=g,change=pr,future=y,obs=sm(out[:,:16]),mu=y@np.arange(-2,3))
 def score(self,card,first=None,receipt=None):
  XX=np.stack([state(card['features'],card['stats'],j,first,receipt) for j in (0,1)]);return self.forward(XX)

