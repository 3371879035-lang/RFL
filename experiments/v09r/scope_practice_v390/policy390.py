"""Frozen public third-step API for V390. No runtime environment, postdecision outcome or current root ID."""
from pathlib import Path
import sys,json
E=Path(__file__).resolve().parent;P9=E.parent/'practice_revises_explanation_v389';sys.path.insert(0,str(P9))
from policy389 import PublicPolicy as Previous
from policy387 import features
from learner389 import encode,design
from model390 import Learner,torch,np,pick,utility
def js(p):return json.loads(p.read_bytes())
class PublicPolicy:
    def __init__(self,run,source,history,stamp='frozen',saved=None):
        root=Path(run);s=js(root/'start.json')['cfg'];self.prev=Previous(P9/'run1',source,history);self.keep=js(root/str(source)/'adopt.json')[history];t=history+'_';f=saved if saved is not None else torch.load(root/str(source)/(stamp+'.pt'),map_location='cpu',weights_only=False)
        self.a=Learner.from_state(f[t+'active'],s);self.u=Learner.from_state(f[t+'uniform'],s);self.w={r:f[t+'trust_'+r] for r in ('active','uniform','global','equal','scalar')}
    def third(self,goal,public_states,submitted,executed,incumbent384,available,role='selected'):
        args=(goal,public_states,submitted,executed,incumbent384,available)
        if role in ('inc389','previous389','retained387'):
            return self.prev.third(*args,role={'inc389':'selected','previous389':'checked_linked','retained387':'retained387'}[role])
        inc=self.prev.third(*args,role='selected');use='checked_active' if self.keep else 'inc389'
        if role=='selected' and use=='inc389':return inc
        role=use if role=='selected' else role;checked=role.startswith('checked_');name=role.replace('checked_','');out=inc.copy();ix=np.flatnonzero(np.asarray(available,bool)&(np.asarray(incumbent384)<0))
        if not len(ix):return out
        o=np.asarray(public_states)[ix];q=np.asarray(submitted)[ix];e=np.asarray(executed)[ix];g=np.asarray(goal)[ix];t=encode(o,q,e);nom=o[:,3,9]
        v4=self.prev.p.v4.predict(features(g,o[:,2],q[:,2],o[:,3],e[:,2]),nom);allow=(v4['pre'][:,:,2]<=v4['pre'][:,:,0])&(v4['post'][:,:,2]<=v4['post'][:,:,0])&(np.arange(4)!=nom[:,None])
        h=(self.u if name=='uniform' else self.a).predict(t,g);vv=h[{'uniform':'v','active':'v','global':'net','equal':'equal','scalar':'scalar'}[name]];c=pick(vv,allow)
        out[ix]=np.where(design(vv,inc[ix],c,g)@self.w[name]>0,c,inc[ix]) if checked else c
        return out
