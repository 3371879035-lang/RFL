"""The revised nominal-owner port is before the unmodified dispatcher, never after act()."""
from dataclasses import replace
from pathlib import Path
import sys
E=Path(__file__).resolve().parent; ROOT=E.parents[2]; P=E.parent/'pre_alarm_feedback_v342'
sys.path.insert(0,str(P))
import run342 as prev
m,v=prev.m,prev.v
class OwnerEpisode(v.Episode):
    def __init__(self,w,r,ps,plan,act,requested):
        super().__init__(w,r,ps,plan,act);self.requested=requested;self.receipt=None
    def inspect(self):
        pair=v.Session.inspect(self)
        if pair is None:return None
        at,j=pair
        b=at.base
        if at.t==0 and self.requested is not None:
            assert self.requested in range(4) and self.requested!=b
            b=self.requested
        out=self.drive.act(at.t,at.x,b,self.trace)
        if at.t==0:
            self.receipt=dict(x=list(at.x),k=at.base,b=self.requested,submitted=b,executed=out)
        return replace(at,action=out),j

def public(spec):
    at,_=v.Session(spec,v.Identity(),None).inspect()
    return list(at.x),at.base

def compact(run):
    return [[list(s.at.x),s.at.base,s.at.action,s.job,s.made,s.heat,int(s.damaged),int(s.missed),list(s.remaining)] for s in run.trace]

