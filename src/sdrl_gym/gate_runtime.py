"""Medium-only learning gates over an immutable Pure + genuine PN-residual pair."""
from __future__ import annotations
import os
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
os.environ.setdefault('OPENBLAS_CORETYPE', 'Prescott')
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
from pathlib import Path
import hashlib, importlib.util, json, sys
sys.dont_write_bytecode = True
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import torch
torch.set_num_threads(1)

HERE = Path(__file__).resolve().parent
ROOT = Path.cwd()

from . import physics as X
from .physics import E
from .noise import corrupt_observation, make_noise_rng


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def serial(value):
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    if isinstance(value, dict): return {str(k): serial(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [serial(v) for v in value]
    return value


def digest(value):
    return hashlib.sha256(json.dumps(serial(value), sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def physical_state(base, obs):
    core = base.unwrapped.core
    out = {'obs': serial(np.asarray(obs, np.float32)), 'goal_pos': serial(core.p.goal_pos)}
    for key in ('e_pos', 'p_pos', 'theta_e', 'psi_e', 'theta_p', 'psi_p', 'v_e', 'v_p', 'a_ey', 'a_ez', 'prev_a_cmd', 't', 'step_count'):
        if hasattr(core, key): out[key] = serial(getattr(core, key))
    return out


class ShapeEnv(gym.Env):
    def __init__(self, dim):
        self.observation_space = spaces.Box(-np.inf, np.inf, (dim,), np.float32)
        self.action_space = spaces.Box(-1., 1., (2,), np.float32)
    def reset(self, *, seed=None, options=None): return np.zeros(self.observation_space.shape, np.float32), {}
    def step(self, action): raise RuntimeError('Shape-only normalizer binding cannot be simulated')


class ExpertBank:
    def __init__(self, domain, manifest_path):
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
        self.domain = domain
        self.dim = 28 if domain == '3d' else 38
        self.models, self.norms, self.hashes = [], [], {}
        manifest_path = Path(manifest_path).resolve()
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        self.hashes[str(manifest_path)] = sha(manifest_path)
        assert manifest['training_reward'] == 'pure', 'Experts must use the shared Pure training reward'
        roles = manifest['domains'][domain]
        self.initial_norm_digests = []
        self.actor_parameter_counts = []
        for role in ('pure', 'pn_residual'):
            spec = roles[role]
            state_path = Path(spec['training_state'])
            if not state_path.is_absolute(): state_path = manifest_path.parent / state_path
            if sha(state_path) != spec['training_state_sha256']:
                raise RuntimeError('Frozen expert training-state SHA mismatch')
            state = json.loads(state_path.read_text(encoding='utf-8'))
            if (state['config']['domain'], state['config']['variant'], state['config']['reward_variant']) != (domain, role, 'pure'):
                raise RuntimeError('Frozen expert training recipe is not the declared shared reward')
            self.hashes[str(state_path)] = spec['training_state_sha256']
            paths = {}
            for kind in ('model', 'normalizer'):
                path = Path(spec[kind])
                if not path.is_absolute(): path = manifest_path.parent / path
                actual = sha(path)
                if actual != spec[kind + '_sha256']:
                    raise RuntimeError(f'Frozen {domain}/{role}/{kind} SHA mismatch')
                paths[kind] = path
                self.hashes[str(path)] = actual
            model = PPO.load(paths['model'], device='cpu')
            if model.observation_space.shape != (self.dim,) or model.action_space.shape != (2,):
                raise RuntimeError(f'Unexpected expert shape: {domain}/{role}')
            model.policy.set_training_mode(False)
            for parameter in model.policy.parameters(): parameter.requires_grad_(False)
            norm = VecNormalize.load(paths['normalizer'], DummyVecEnv([lambda: ShapeEnv(self.dim)]))
            norm.training = False
            norm.norm_reward = False
            self.models.append(model)
            self.norms.append(norm)
            self.initial_norm_digests.append(self.norm_digest(norm))
            self.actor_parameter_counts.append(sum(p.numel() for name, p in model.policy.named_parameters()
                                                   if name.startswith('mlp_extractor.policy_net') or name.startswith('action_net') or name == 'log_std'))
        self.initial_policy_digests = [self.policy_digest(model) for model in self.models]

    @staticmethod
    def policy_digest(model):
        h = hashlib.sha256()
        for name, tensor in sorted(model.policy.state_dict().items()):
            a = tensor.detach().cpu().contiguous().numpy()
            h.update(name.encode()); h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
        return h.hexdigest()

    @staticmethod
    def norm_digest(norm):
        return digest({'mean': norm.obs_rms.mean, 'var': norm.obs_rms.var, 'count': norm.obs_rms.count,
                       'clip_obs': norm.clip_obs, 'epsilon': norm.epsilon, 'norm_obs': norm.norm_obs})

    def validate_frozen(self):
        for path, expected in self.hashes.items():
            if sha(path) != expected: raise RuntimeError('Frozen input changed: ' + path)
        assert [self.norm_digest(n) for n in self.norms] == self.initial_norm_digests
        assert [self.policy_digest(m) for m in self.models] == self.initial_policy_digests
        assert all(not n.training for n in self.norms)
        assert all(not p.requires_grad for m in self.models for p in m.policy.parameters())
        return True

    def actions(self, raw, core):
        obs = np.asarray(raw, dtype=np.float32)[None, :]
        with torch.inference_mode():
            outputs = [np.asarray(model.predict(norm.normalize_obs(obs.copy()), deterministic=True)[0][0], np.float32)
                       for model, norm in zip(self.models, self.norms)]
        pure, delta = outputs
        complete, detail = X.compose(core, delta, self.domain)
        return pure, complete, delta, detail


_BANK = {}
def bank(domain, manifest_path):
    manifest_path = Path(manifest_path).resolve()
    key = (domain, str(manifest_path), sha(manifest_path))
    if key not in _BANK: _BANK[key] = ExpertBank(domain, manifest_path)
    return _BANK[key]


class GateEnv(gym.Env):
    metadata = {}
    def __init__(self, config, worker_index, development=False):
        super().__init__()
        self.config, self.worker_index, self.development = config, worker_index, development
        self.domain, self.mode, self.period = config['domain'], config['input'], int(config['period'])
        self.method = config.get('method', 'discrete_gate')
        support = config.get('train_support', 'medium')
        if support != 'medium': raise ValueError('This high-level runner accepts Medium only')
        if config.get('development_support', 'medium') != 'medium': raise ValueError('Development must be Medium')
        seed = config['development_scenario_seed'] if development else config['scenario_worker_seeds'][worker_index]
        self.base = E.make_env(self.domain, 'pure', support, seed=seed)
        self.bank = bank(self.domain, config['experts_manifest'])
        dim = self.bank.dim + {'state': 0, 'state_actions': 4, 'full': 6}[self.mode]
        self.observation_space = spaces.Box(-np.inf, np.inf, (dim,), np.float32)
        self.action_space = spaces.Box(-1., 1., (1,), np.float32) if self.method == 'soft_moe' else spaces.Discrete(2)
        self.episode_index = -1
        self.control_checks_performed = 0

    def _measure(self):
        self.measured = corrupt_observation(self._raw, self.noise_rng, self.config['noise_level'])
        self.ap, self.ar, self.delta, self.pn_detail = self.bank.actions(self.measured, self.base.unwrapped.core)

    def features(self):
        if self.mode == 'state': return self.measured.copy()
        parts = [self.measured, self.ap, self.ar]
        if self.mode == 'full': parts.append(self.ar - self.ap)
        return np.concatenate(parts).astype(np.float32)

    def control_snapshot(self):
        return serial({'pure_full_action': self.ap, 'pn_residual_raw_network_action': self.delta,
                       'pn_residual_full_action': self.ar, 'pn_detail': self.pn_detail})

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.episode_index += 1
        self._raw, info = self.base.reset(seed=seed, options=options)
        noise_base = self.config['development_noise_seed'] if self.development else self.config['noise_worker_seeds'][self.worker_index]
        self.noise_rng = make_noise_rng(noise_base, self.episode_index)
        self.initial = physical_state(self.base, self._raw)
        self.initial_sha256 = digest(self.initial)
        self.episode_physical_steps = self.episode_decisions = self.episode_switches = 0
        self.episode_return = self.episode_alpha_variation = self.episode_residual_decision_weight = self.episode_residual_physical_weight = 0.
        self.episode_expert_counts, self.episode_expert_physical_counts, self.episode_action_saturation = [0, 0], [0, 0], [0, 0]
        self.previous = self.previous_alpha = None
        self.reset_seed = seed
        self._measure()
        self.initial_control = self.control_snapshot()
        return self.features(), info

    def step(self, action):
        if self.method == 'soft_moe':
            a = float(np.asarray(action).reshape(-1)[0])
            if not np.isfinite(a): raise ValueError('Nonfinite soft mixture action')
            alpha, choice, switch = float((np.clip(a, -1., 1.) + 1.) / 2.), -1, 0
        else:
            choice = int(np.asarray(action).reshape(-1)[0])
            if choice not in (0, 1): raise ValueError('Invalid categorical expert')
            alpha = float(choice)
            switch = int(self.previous is not None and self.previous != choice)
            self.previous = choice
        variation = abs(alpha - self.previous_alpha) if self.previous_alpha is not None else 0.
        self.previous_alpha = alpha
        physical, reward, sat = 0, 0., [0, 0]
        term = trunc = False
        info = {}
        for _ in range(self.period):
            if self.method == 'soft_moe':
                control = np.clip((1. - alpha) * self.ap + alpha * self.ar, -1., 1.).astype(np.float32)
            else:
                control = self.ar if choice else self.ap
            for k in (0, 1): sat[k] += int(abs(float(control[k])) >= .999)
            core = self.base.unwrapped.core
            check = self.config.get('verify_control_each_step', False) or self.episode_physical_steps + physical < 2
            if check:
                expected = np.clip(control.astype(float) * X.limits_structural(core, self.domain), -self.pn_detail['limits'], self.pn_detail['limits'])
            self._raw, r, term, trunc, info = self.base.step(control)
            if check:
                np.testing.assert_allclose(np.asarray(core.prev_a_cmd)[[1, 0]], expected, rtol=1e-6, atol=1e-5)
                self.control_checks_performed += 1
            reward += float(r)
            physical += 1
            self._measure()
            if term or trunc: break
        self.episode_physical_steps += physical
        self.episode_decisions += 1
        self.episode_switches += switch
        self.episode_return += reward
        self.episode_alpha_variation += variation
        self.episode_residual_decision_weight += alpha
        self.episode_residual_physical_weight += alpha * physical
        if choice >= 0:
            self.episode_expert_counts[choice] += 1
            self.episode_expert_physical_counts[choice] += physical
        for k in (0, 1): self.episode_action_saturation[k] += sat[k]
        info = dict(info, physical_steps=physical, expert_choice=choice, switch=switch, alpha=alpha,
                    alpha_variation=variation, action_saturation=sat)
        if term or trunc:
            record = self.record()
            record.update(terminal={k: bool(v) for k, v in info.items() if k.startswith('done_')},
                          terminated=bool(term), truncated=bool(trunc), success=bool(info.get('done_goal', False)), complete=True)
            info['episode_record'] = record
        # Preserve original gate termination semantics; no time-limit bootstrap change.
        return self.features(), reward, bool(term or trunc), False, info

    def record(self):
        return dict(domain=self.domain, method=self.method, support='medium', env_index=self.worker_index,
                    episode_index=self.episode_index, reset_seed=self.reset_seed,
                    initial=self.initial, initial_sha256=self.initial_sha256, current=physical_state(self.base, self._raw),
                    physical_steps=self.episode_physical_steps, decisions=self.episode_decisions, switches=self.episode_switches,
                    expert_counts=list(self.episode_expert_counts), expert_physical_counts=list(self.episode_expert_physical_counts),
                    action_saturation=list(self.episode_action_saturation), raw_return=self.episode_return,
                    alpha_variation=self.episode_alpha_variation, residual_decision_weight=self.episode_residual_decision_weight,
                    residual_physical_weight=self.episode_residual_physical_weight, initial_control=self.initial_control,
                    current_control=self.control_snapshot(), complete=False)

    def rng_record(self):
        core = self.base.unwrapped.core
        base_rng = getattr(self.base.unwrapped, 'np_random', None)
        return dict(noise_rng=serial(self.noise_rng.bit_generator.state),
                    scenario_rng=serial(self.base.rng.bit_generator.state),
                    base_np_random=serial(base_rng.bit_generator.state) if base_rng is not None else None,
                    core_parameters=serial(vars(core.p)), core_state=serial({k: v for k, v in vars(core).items() if k != 'p'}),
                    measured=serial(self.measured), raw=serial(self._raw), cached_control=self.control_snapshot(),
                    episode_index=self.episode_index, record=self.record())

    def frozen_checks(self):
        return {'bank_frozen': self.bank.validate_frozen(), 'control_checks_performed': self.control_checks_performed,
                'norm_digests': self.bank.initial_norm_digests, 'policy_digests': self.bank.initial_policy_digests}

    def close(self): self.base.close()


def env_factory(config, index):
    from stable_baselines3.common.monitor import Monitor
    return Monitor(GateEnv(config, index))
