"""Process observations only. The terminal reward, goal bit, trial index, case ID and judge are not features."""
import numpy as np
FN=['number_of_triggered_edits','first_trigger_step_or_minus_one','observable_path_change_class','comparable_local_window_fraction']+[f'first_visible_code_{i}' for i in range(8)]+[f'local_signed_displacement_{i}' for i in range(8)]+[f'local_absolute_displacement_{i}' for i in range(8)]
def entry0(t,j,key):
 d=t[key];return d[j] if j in d else d[str(j)]
def process(t,j):
 f=entry0(t,j,'fire');loc=entry0(t,j,'loc');return np.array([len(f),min(f) if f else -1,entry0(t,j,'y')[0],loc[16],*entry0(t,j,'event')[:8],*loc[:16]],np.float32)
def key_input(r,px,stats,s,o,inc):
 n=len(r);I=np.arange(n)[:,None];ix=np.stack((s,1-s),axis=1);return np.column_stack((r[:,:34],px[I,ix].reshape(n,-1),stats[I,ix].reshape(n,-1),np.eye(8)[o],inc)).astype('float32')
