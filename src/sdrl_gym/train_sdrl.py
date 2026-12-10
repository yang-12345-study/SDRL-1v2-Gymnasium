"""Fresh Medium gate/Soft-MoE runs with a fixed physical budget and complete accounting."""
from __future__ import annotations
import os
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
os.environ.setdefault('OPENBLAS_CORETYPE', 'Prescott')
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
from pathlib import Path
import argparse, csv, json, pickle, random, sys, time, traceback
sys.dont_write_bytecode = True
from functools import partial
import numpy as np
import torch
torch.set_num_threads(1)
HERE = Path(__file__).resolve().parent
ROOT = Path.cwd()
sys.path.insert(0, str(HERE))
from .gate_runtime import GateEnv, bank, env_factory, serial, sha
from .validation import validate_gate_config
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize


def atomic(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(serial(value), ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temp.replace(path)


class BudgetReached(Exception): pass


def checkpoint(model, norm, raw, out, tag, state):
    model.save(out / (tag + '.zip'))
    norm.save(out / (tag + '_vecnorm.pkl'))
    rng = {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state(),
           'workers': raw.env_method('rng_record'), 'physical_steps': state['physical_steps'],
           'controller_decisions': model.num_timesteps, 'optimizer_steps': state['optimizer_steps']}
    with (out / (tag + '_rng.pkl')).open('wb') as f: pickle.dump(rng, f, protocol=5)
    meta = {'physical_steps': state['physical_steps'], 'controller_decisions': model.num_timesteps,
            'ppo_epoch_counter': model._n_updates, 'optimizer_steps': state['optimizer_steps'],
            'model_sha256': sha(out / (tag + '.zip')), 'normalizer_sha256': sha(out / (tag + '_vecnorm.pkl')),
            'rng_sha256': sha(out / (tag + '_rng.pkl')),
            'note': 'SB3 zip includes optimizer. RNG and worker physical states saved; no unaudited model-only resume.'}
    try:
        restored = PPO.load(out / (tag + '.zip'), device='cpu')
        probe = np.zeros((1, *model.observation_space.shape), np.float32)
        np.testing.assert_array_equal(model.predict(probe, deterministic=True)[0], restored.predict(probe, deterministic=True)[0])
        assert all(torch.equal(t, restored.policy.state_dict()[name]) for name, t in model.policy.state_dict().items())
        with (out / (tag + '_vecnorm.pkl')).open('rb') as f: restored_norm = pickle.load(f)
        np.testing.assert_array_equal(restored_norm.obs_rms.mean, norm.obs_rms.mean)
        np.testing.assert_array_equal(restored_norm.obs_rms.var, norm.obs_rms.var)
        assert restored_norm.obs_rms.count == norm.obs_rms.count
        meta['save_load_exact_tensors_action_and_rms'] = True
    finally:
        random.setstate(rng['python']); np.random.set_state(rng['numpy']); torch.set_rng_state(rng['torch'])
    atomic(out / (tag + '.json'), meta)
    return meta


def develop(model, norm, config):
    """Medium only, isolated learner RNG; scores never select a checkpoint."""
    rng = (random.getstate(), np.random.get_state(), torch.get_rng_state())
    env = GateEnv(config, 0, development=True)
    rows = []
    try:
        for case in range(config['development_n']):
            obs, _ = env.reset(seed=config['development_reset_base'] + case)
            done = False
            while not done:
                action = model.predict(norm.normalize_obs(obs[None, :]), deterministic=True)[0][0]
                obs, _, done, _, info = env.step(action)
            rows.append(dict(case_id=case, **info['episode_record']))
    finally:
        env.close(); random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
    return {'support': 'medium', 'n': len(rows), 'success': sum(int(r['success']) for r in rows),
            'physical_steps': sum(r['physical_steps'] for r in rows), 'rows': rows}


def train(config_path, preflight=False, preflight_tag='default', preflight_n_envs=1, output=None):
    config_path = Path(config_path)
    cfg = json.loads(config_path.read_text(encoding='utf-8'))
    validate_gate_config(cfg, preflight)
    if not Path(cfg['experts_manifest']).is_absolute():
        cfg['experts_manifest'] = str((Path.cwd() / cfg['experts_manifest']).resolve())
    assert cfg['train_support'] == cfg['development_support'] == 'medium'
    assert cfg['initialization'] == 'fresh_random_no_old_gate_or_teacher'
    if preflight:
        if preflight_n_envs not in (1, 4): raise ValueError('Preflight n_envs must be 1 or 4')
        cfg = dict(cfg, physical_budget=512, n_envs=preflight_n_envs, rollout_steps=32, n_epochs=2, development_n=2,
                   checkpoint_interval=10**9, verify_control_each_step=True,
                   output='preflight/gates/' + cfg['job_id'] + '_' + preflight_tag,
                   preflight=True, preflight_tag=preflight_tag)
    if output is not None: cfg['output'] = str(output)
    out = Path(cfg['output'])
    if not out.is_absolute(): out = ROOT / out
    out.mkdir(parents=True, exist_ok=False)
    atomic(out / 'run.lock', {'pid': os.getpid(), 'argv': sys.argv, 'started_unix': time.time()})
    start = time.time()
    source_files = [p for p in HERE.rglob('*') if p.is_file() and p.suffix in ('.py', '.json')
                    and '__pycache__' not in p.parts and p.name not in ('gate_jobs.json',)]
    # Source package files are fixed before dispatch; task configs live at root/configs.
    sources = {p.relative_to(HERE).as_posix(): sha(p) for p in source_files}
    state = {'status': 'initializing', 'job_id': cfg['job_id'], 'domain': cfg['domain'], 'seed': cfg['seed'],
             'method': cfg['method'], 'config': cfg, 'config_sha256': sha(config_path), 'source_hashes': sources,
             'pid': os.getpid(), 'started_unix': start, 'physical_budget': cfg['physical_budget'],
             'physical_steps': 0, 'controller_decisions': 0, 'trained_controller_decisions': 0,
             'completed_episodes': 0, 'completed_episode_physical_steps': 0, 'completed_episode_decisions': 0,
             'expert_counts': [0, 0], 'expert_physical_counts': [0, 0], 'switches': 0,
             'residual_decision_weight': 0., 'residual_physical_weight': 0., 'alpha_variation': 0.,
             'action_saturation': [0, 0], 'evaluation_physical_steps': 0, 'optimizer_steps': 0,
             'checkpoint_selection': 'precommitted_final_all_three_seeds_no_test_selection',
             'max_budget_overshoot': cfg['n_envs'] * cfg['rollout_steps'] * cfg['period'] - 1,
             'numeric_backend': {'OPENBLAS_CORETYPE': os.environ.get('OPENBLAS_CORETYPE'), 'torch_threads': 1,
                                 'CUDA_VISIBLE_DEVICES': os.environ['CUDA_VISIBLE_DEVICES']},
             'record_scope': 'complete episode initial/terminal states and unfinished tails; not a full training decision-state trajectory',
             'recovery': 'Preserve failed run. Technical retry must have a new retry_id; no automatic partial model-only resume.'}
    def report():
        state.update(updated_unix=time.time(), wall_s=time.time() - start)
        atomic(out / 'state.json', state)
        atomic(out / 'metadata.json', state)
    report()
    raw = norm = episodes = progress = metrics = None
    try:
        experts = bank(cfg['domain'], cfg['experts_manifest'])
        state['frozen_expert_hashes'] = experts.hashes
        state['expert_actor_parameter_counts'] = experts.actor_parameter_counts
        factories = [partial(env_factory, cfg, i) for i in range(cfg['n_envs'])]
        raw = SubprocVecEnv(factories, start_method=cfg.get('start_method', 'spawn')) if cfg['n_envs'] > 1 else DummyVecEnv(factories)
        norm = VecNormalize(raw, norm_obs=True, norm_reward=True, clip_obs=10., gamma=cfg['gamma'])
        model = PPO('MlpPolicy', norm, seed=cfg['learner_seed'], device='cpu', verbose=0,
                    gamma=cfg['gamma'], gae_lambda=cfg['gae_lambda'], learning_rate=cfg['learning_rate'],
                    n_steps=cfg['rollout_steps'], batch_size=min(cfg['batch_size'], cfg['n_envs'] * cfg['rollout_steps']),
                    n_epochs=cfg['n_epochs'], ent_coef=cfg['entropy_coefficient'], clip_range=cfg['clip_range'],
                    policy_kwargs={'net_arch': {'pi': [cfg['width']] * 2, 'vf': [cfg['width']] * 2}})
        # PPO(seed=...) calls set_random_seed and overwrites pending VecEnv seeds.
        # Apply the declared physical reset stream after model construction.
        raw.seed(cfg['reset_seed_base'])
        state['actor_parameter_count'] = sum(p.numel() for name, p in model.policy.named_parameters()
                                             if name.startswith('mlp_extractor.policy_net') or name.startswith('action_net') or name == 'log_std')
        state['policy_parameter_count'] = sum(p.numel() for p in model.policy.parameters())
        original_step = model.policy.optimizer.step
        def counted_step(*args, **kwargs):
            result = original_step(*args, **kwargs)
            state['optimizer_steps'] += 1
            return result
        model.policy.optimizer.step = counted_step
        atomic(out / 'configuration.json', cfg)
        episodes = (out / 'training_episodes.jsonl').open('x', encoding='utf-8')
        metrics = (out / 'metrics.jsonl').open('x', encoding='utf-8')
        progress = (out / 'progress.csv').open('x', encoding='utf-8', newline='')
        fields = ['physical_steps', 'controller_decisions', 'trained_controller_decisions', 'ppo_epoch_counter',
                  'optimizer_steps', 'recent_success', 'recent_return', 'switches', 'expert0_decisions',
                  'expert1_decisions', 'residual_decision_weight', 'alpha_variation', 'wall_s', 'physical_steps_per_s']
        writer = csv.DictWriter(progress, fieldnames=fields); writer.writeheader()
        class Tracker(BaseCallback):
            def __init__(self):
                super().__init__(); self.initial = False; self.next_report = 25000
                self.next_checkpoint = cfg['checkpoint_interval']; self.recent = []
            def _on_rollout_start(self):
                state.update(trained_controller_decisions=self.num_timesteps, ppo_epoch_counter=model._n_updates)
                if not self.initial:
                    initial_records = raw.env_method('record')
                    actual = [r['reset_seed'] for r in initial_records]
                    assert actual == [cfg['reset_seed_base'] + i for i in range(cfg['n_envs'])]
                    state['actual_first_reset_seeds'] = actual
                    state['actual_initial_state_sha256'] = [r['initial_sha256'] for r in initial_records]
                    checkpoint(model, norm, raw, out, 'initial', state); self.initial = True
                if state['physical_steps'] >= self.next_checkpoint or state['physical_steps'] >= cfg['physical_budget']:
                    tag = f"ckpt_p{state['physical_steps']:09d}"
                    checkpoint(model, norm, raw, out, tag, state)
                    result = develop(model, norm, cfg)
                    state['evaluation_physical_steps'] += result['physical_steps']
                    atomic(out / (tag + '_development.json'), result)
                    with (out / 'development_curve.jsonl').open('a', encoding='utf-8') as f:
                        f.write(json.dumps({'physical_steps': state['physical_steps'], 'support': 'medium',
                                            'n': result['n'], 'success': result['success'],
                                            'evaluation_physical_steps': result['physical_steps']}) + '\n')
                    while self.next_checkpoint <= state['physical_steps']: self.next_checkpoint += cfg['checkpoint_interval']
                report()
                if state['physical_steps'] >= cfg['physical_budget']: raise BudgetReached()
            def _on_step(self):
                for info in self.locals['infos']:
                    physical, choice, alpha = int(info['physical_steps']), int(info['expert_choice']), float(info['alpha'])
                    state['physical_steps'] += physical
                    state['residual_decision_weight'] += alpha
                    state['residual_physical_weight'] += alpha * physical
                    state['switches'] += int(info['switch']); state['alpha_variation'] += float(info['alpha_variation'])
                    if choice >= 0:
                        state['expert_counts'][choice] += 1; state['expert_physical_counts'][choice] += physical
                    for k in (0, 1): state['action_saturation'][k] += info['action_saturation'][k]
                    if 'episode_record' in info:
                        row = info['episode_record']
                        assert row['decisions'] == (row['physical_steps'] + cfg['period'] - 1) // cfg['period']
                        if cfg['method'] != 'soft_moe':
                            assert row['decisions'] == sum(row['expert_counts'])
                            assert row['physical_steps'] == sum(row['expert_physical_counts'])
                        episodes.write(json.dumps(serial(row), ensure_ascii=False) + '\n'); episodes.flush()
                        state['completed_episodes'] += 1
                        state['completed_episode_physical_steps'] += row['physical_steps']
                        state['completed_episode_decisions'] += row['decisions']
                        self.recent.append((int(row['success']), row['raw_return'])); self.recent = self.recent[-100:]
                state['controller_decisions'] = self.num_timesteps
                if state['physical_steps'] >= self.next_report:
                    row = {k: state[k] for k in fields if k in state}
                    row.update(ppo_epoch_counter=model._n_updates, recent_success=float(np.mean([x[0] for x in self.recent])) if self.recent else None,
                               recent_return=float(np.mean([x[1] for x in self.recent])) if self.recent else None,
                               expert0_decisions=state['expert_counts'][0], expert1_decisions=state['expert_counts'][1],
                               wall_s=time.time() - start, physical_steps_per_s=state['physical_steps'] / max(time.time() - start, 1e-6))
                    writer.writerow(row); progress.flush(); metrics.write(json.dumps(row) + '\n'); metrics.flush()
                    self.next_report += 25000; report()
                return True
        state['status'] = 'running'; report()
        try:
            model.learn(total_timesteps=max(cfg['physical_budget'] * 2, cfg['n_envs'] * cfg['rollout_steps'] + 1), callback=Tracker())
        except BudgetReached: pass
        assert cfg['physical_budget'] <= state['physical_steps'] <= cfg['physical_budget'] + state['max_budget_overshoot']
        assert state['trained_controller_decisions'] == state['controller_decisions'] == model.num_timesteps
        tails = raw.env_method('record'); atomic(out / 'unfinished_episode_tails.json', tails)
        assert state['completed_episode_physical_steps'] + sum(r['physical_steps'] for r in tails) == state['physical_steps']
        assert state['completed_episode_decisions'] + sum(r['decisions'] for r in tails) == state['controller_decisions']
        totals = {'expert_counts': [0, 0], 'expert_physical_counts': [0, 0], 'switches': 0,
                  'residual_decision_weight': 0., 'residual_physical_weight': 0., 'alpha_variation': 0.}
        def accumulate(row):
            for key in ('expert_counts', 'expert_physical_counts'):
                for k in (0, 1): totals[key][k] += row[key][k]
            for key in ('switches', 'residual_decision_weight', 'residual_physical_weight', 'alpha_variation'): totals[key] += row[key]
        episodes.flush()
        with (out / 'training_episodes.jsonl').open(encoding='utf-8') as f:
            for line in f: accumulate(json.loads(line))
        for row in tails: accumulate(row)
        for key, value in totals.items(): np.testing.assert_allclose(value, state[key], rtol=1e-10, atol=1e-7)
        checks = raw.env_method('frozen_checks'); atomic(out / 'frozen_worker_checks.json', checks)
        final = checkpoint(model, norm, raw, out, 'final', state)
        experts.validate_frozen()
        for rel, expected in sources.items(): assert sha(HERE / rel) == expected, rel
        state.update(status='complete', completed_unix=time.time(), episode_accounting='PASS',
                     control_checks_performed=sum(x['control_checks_performed'] for x in checks),
                     frozen_experts_and_rms='PASS', model_sha256=final['model_sha256'], normalizer_sha256=final['normalizer_sha256'],
                     training_episode_log_sha256=sha(out / 'training_episodes.jsonl'), tails_sha256=sha(out / 'unfinished_episode_tails.json'))
        binding = {'status': 'complete', 'job_id': cfg['job_id'], 'training_support': 'medium',
                   'preflight': bool(cfg.get('preflight', False)),
                   'asset': {'model': str((out / 'final.zip').resolve()),
                             'normalizer': str((out / 'final_vecnorm.pkl').resolve()),
                             'model_sha256': final['model_sha256'], 'normalizer_sha256': final['normalizer_sha256'],
                             'action_contract': 'soft_gate' if cfg['method'] == 'soft_moe' else 'discrete_gate'},
                   'gate_configuration': {k: cfg[k] for k in ('domain', 'seed', 'variant', 'method', 'input', 'width', 'period', 'noise_level')},
                   'config_sha256': state['config_sha256'], 'source_hashes': sources,
                   'frozen_expert_hashes': experts.hashes,
                   'eligible_as_medium_teacher': cfg['variant'] == 'input_full' and not cfg.get('preflight', False)}
        atomic(out / 'binding.json', binding)
        state['binding_sha256'] = sha(out / 'binding.json')
        report()
        print(json.dumps(serial(state), ensure_ascii=False), flush=True)
    except BaseException:
        state.update(status='failed', error=traceback.format_exc()); report(); raise
    finally:
        for stream in (episodes, progress, metrics):
            if stream is not None: stream.close()
        if norm is not None: norm.close()
        elif raw is not None: raw.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--preflight-tag', default='default')
    parser.add_argument('--preflight-n-envs', type=int, default=1)
    args = parser.parse_args()
    train(args.config, args.preflight, args.preflight_tag, args.preflight_n_envs, args.output)
