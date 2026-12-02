import hashlib,json
import numpy as np
def clean(v):
 if isinstance(v,np.ndarray):return v.tolist()
 if isinstance(v,np.generic):return v.item()
 if isinstance(v,dict):return {str(k):clean(x) for k,x in v.items()}
 if isinstance(v,(tuple,list)):return [clean(x) for x in v]
 return v
def digest(v):return hashlib.sha256(json.dumps(clean(v),sort_keys=True,separators=(',',':')).encode()).hexdigest()
def state(env,obs):
 core=env.unwrapped.core;v={'obs':np.asarray(obs,np.float32).tolist(),'goal_pos':list(core.p.goal_pos)}
 for name in ('e_pos','p_pos','theta_e','psi_e','theta_p','psi_p','v_e','v_p','a_ey','a_ez','prev_a_cmd','t','step_count'):
  if hasattr(core,name):v[name]=clean(getattr(core,name))
 return v
