"""Bridge the two shared-Pure-reward physics packages to the training runners."""
import importlib
import numpy as np

PACKAGES={'3d':'frozen_expert_3d_env','aero':'frozen_expert_aero_env'}
PN_CONFIG={
    '3d':{'N':3.0,'pn_clip_ratio':1.0,'residual_ratio':0.35},
    'aero':{'N':3.0,'pn_clip_ratio':0.60,'residual_ratio':0.60},
}

def load(domain,name):
    if domain not in PACKAGES:raise ValueError('Domain must be 3d or aero')
    return importlib.import_module(PACKAGES[domain]+'._loader').load_original(name)

class SharedRewardPhysics:
    @staticmethod
    def make_env(domain,variant,band,seed=0,**kwargs):
        if variant not in ('pure','residual'):raise ValueError('Unknown action variant')
        # Action composition is external; the underlying environment receives a
        # complete physical command and always uses the same reward parameters.
        return load(domain,'scenario').make_env(domain,'pure',band,seed=seed,**kwargs)

E=SharedRewardPhysics()

def command(core,action,domain,residual_ratio=None):
    if residual_ratio is not None and residual_ratio!=PN_CONFIG[domain]['residual_ratio']:
        raise ValueError('This release retains the fixed original PN residual authority')
    return load(domain,'pn').command(core,action,domain)

def limits_structural(core,domain):
    p=core.p
    return np.array([p.a_max_ey,p.a_max_ez] if domain=='3d' else [p.a_struct_ey,p.a_struct_ez],dtype=float)

def compose(core,delta,domain):
    detail=command(core,delta,domain)
    structural=limits_structural(core,domain)
    full=np.clip(detail['command_before_limits']/structural,-1.,1.).astype(np.float32)
    applied=np.clip(full.astype(float)*structural,-detail['limits'],detail['limits'])
    return full,{**detail,'full_normalized_action':full,
                 'command_sent_before_dynamic_limits':full.astype(float)*structural,
                 'command_applied_expected':applied}
