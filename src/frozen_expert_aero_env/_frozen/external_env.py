"""External PN composition; the original environment receives a complete action."""
import importlib.util
from pathlib import Path
import sys
import gymnasium as gym
import numpy as np
from pn_control import command,PN_CONFIG
from reward_trace import instrument

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('preflight_frozen_base',HERE/'source/sns_base_env.py')
E=importlib.util.module_from_spec(spec);sys.modules[spec.name]=E;spec.loader.exec_module(E)
E.SRC=str(HERE/'source/env')


def limits_structural(core,domain):
    p=core.p
    return np.array([p.a_max_ey,p.a_max_ez] if domain=='3d' else [p.a_struct_ey,p.a_struct_ez],dtype=float)


def compose(core,delta,domain):
    detail=command(core,delta,domain)
    structural=limits_structural(core,domain)
    total=np.clip(detail['command_before_limits']/structural,-1.,1.).astype(np.float32)
    applied=np.clip(total.astype(float)*structural,-detail['limits'],detail['limits'])
    low=np.clip(detail['pn_command']-PN_CONFIG[domain]['residual_ratio']*detail['limits'],-detail['limits'],detail['limits'])
    high=np.clip(detail['pn_command']+PN_CONFIG[domain]['residual_ratio']*detail['limits'],-detail['limits'],detail['limits'])
    return total,{**detail,'full_normalized_action':total,'command_sent_before_dynamic_limits':total.astype(float)*structural,
                  'command_applied_expected':applied,'reachable_low':low,'reachable_high':high}


class DiagnosticEnv(gym.Wrapper):
    def __init__(self,domain,scenario_seed,reset_seed,trace=True):
        super().__init__(E.make_env(domain,'residual','train',seed=scenario_seed))
        self.domain=domain;self.reset_seed=reset_seed;self.trace=trace
        self.base=self.env.unwrapped;self.core=self.base.core
        if trace:
            self.core_labels=instrument(self.core,'reward')
            self.boundary_labels=instrument(self.base,'r')

    def reset(self,**kwargs):
        return self.env.reset(seed=self.reset_seed)

    def step_control(self,action,mode):
        action=np.asarray(action,dtype=float).reshape(2)
        if mode=='residual':total,detail=compose(self.core,action,self.domain)
        elif mode=='full':
            total=np.clip(action,-1,1).astype(np.float32)
            _,detail=compose(self.core,[0.,0.],self.domain)
            structural=limits_structural(self.core,self.domain)
            detail['full_normalized_action']=total
            detail['command_sent_before_dynamic_limits']=total.astype(float)*structural
            detail['command_applied_expected']=np.clip(total.astype(float)*structural,-detail['limits'],detail['limits'])
        else:raise ValueError(mode)
        if self.trace:
            self.core._audit_reward_terms={};self.base._audit_reward_terms={}
        obs,reward,term,trunc,info=self.env.step(total)
        terms={}
        if self.trace:
            for values in (self.core._audit_reward_terms,self.base._audit_reward_terms):
                for key,value in values.items():terms[key]=terms.get(key,0.)+value
            np.testing.assert_allclose(sum(terms.values()),reward,rtol=1e-10,atol=1e-8)
            if 'full_input_quadratic' in terms:
                np.testing.assert_allclose(terms['full_input_quadratic'],-.01*float(np.sum(total.astype(float)**2)),atol=1e-12)
        applied=np.asarray(self.core.prev_a_cmd)[[1,0]]
        np.testing.assert_allclose(applied,detail['command_applied_expected'],rtol=1e-6,atol=1e-5)
        return obs,reward,term,trunc,{**info,'reward_terms_raw':terms,'control':detail,
                                      'input_penalty_semantics':'complete_normalized_control'}

    def step(self,action):return self.step_control(action,'residual')
