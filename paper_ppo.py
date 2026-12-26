"""CPU PPO for Gym simulations."""
import os
import platform
if platform.machine().lower() in ('x86_64', 'amd64'):
    os.environ.setdefault('OPENBLAS_CORETYPE', 'Prescott')

import argparse
from runtime_inputs import budget_for, collect
import importlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical, Independent, Normal

CONFIG = json.loads((Path(__file__).parent / 'configs/paper.json').read_text())
STAGES = ('pure', 'pn_residual', 'sdrl_nn', 'standalone_pure', 'standalone_pn_residual')


def settings(domain, stage):
    d = CONFIG[domain]
    c = d[stage.removeprefix('standalone_')].copy()
    if stage.startswith('standalone_'):
        c.update(hidden=d['standalone_hidden'])
    return c


def network(n, hidden, out):
    layers = []
    for width in hidden:
        layers.extend([nn.Linear(n, width), nn.Tanh()])
        n = width
    return nn.Sequential(*layers, nn.Linear(n, out))


class Policy(nn.Module):
    def __init__(self, domain, stage):
        super().__init__()
        self.domain, self.stage = domain, stage
        self.selector = stage == 'sdrl_nn'
        n = (28 if domain == '3d' else 38) + 6 * self.selector
        hidden = settings(domain, stage)['hidden']
        self.actor = network(n, hidden, 2)
        self.critic = network(n, hidden, 1)
        if not self.selector:
            self.log_std = nn.Parameter(torch.zeros(2))
        self.register_buffer('count', torch.tensor(1.e-4, dtype=torch.float64))
        self.register_buffer('mean', torch.zeros(n, dtype=torch.float64))
        self.register_buffer('m2', torch.full((n,), 1.e-4, dtype=torch.float64))

    @torch.no_grad()
    def normalize(self, x, update=False):
        x = torch.as_tensor(np.asarray(x), dtype=torch.float64)
        if update:
            if not self.training:
                raise RuntimeError('Frozen normalization statistics')
            delta = x.mean(0) - self.mean
            total = self.count + len(x)
            self.m2 += x.var(0, unbiased=False)*len(x) + delta.square()*self.count*len(x)/total
            self.mean += delta*len(x)/total
            self.count.copy_(total)
        return ((x-self.mean)/(self.m2/self.count+1e-8).sqrt()).clamp(-10, 10).float()

    def distribution(self, x):
        y = self.actor(x)
        if self.selector:
            return Categorical(logits=y)
        return Independent(Normal(y, self.log_std.exp()), 1)

    @torch.no_grad()
    def predict(self, obs):
        y = self.actor(self.normalize(obs))
        return (y.argmax(-1) if self.selector else y.clamp(-1, 1)).numpy()


def load(root, domain, stage):
    data = torch.load(root / (stage+'.pt'), map_location='cpu', weights_only=True)
    if (data['domain'], data['stage']) != (domain, stage):
        raise ValueError('Checkpoint domain or stage mismatch')
    model = Policy(domain, stage)
    model.load_state_dict(data['model'])
    return model.eval().requires_grad_(False)


class Episode:
    def __init__(self, env, experts=()):
        self.env = env
        self.experts = experts

    def reset(self, seed=None):
        self.obs, self.info = self.env.reset(seed=seed)
        return self.features()

    def features(self):
        if not self.experts:
            return self.obs
        pure, residual = self.experts
        p = pure.predict(self.obs)
        r, _ = self.env.get_wrapper_attr('decode_residual')(residual.predict(self.obs))
        self.commands = (p, r)
        return np.concatenate([self.obs, p, r, r-p]).astype(np.float32)

    def advance(self, action, length):
        rewards = []
        for k in range(length):
            if self.experts and k:
                self.features()
            command = self.commands[int(action)] if self.experts else np.clip(action, -1., 1.)
            self.obs, r, term, trunc, self.info = self.env.step(command)
            rewards.append(float(r))
            if term or trunc:
                break
        self.window = rewards
        return sum(rewards), term or trunc, len(rewards)


def update(model, opt, cfg, trajectories, bootstrap):
    rows = []
    for traj, value in zip(trajectories, bootstrap):
        gae = 0.
        for x, act, logp, old_v, reward, done in reversed(traj):
            gamma = 0. if done else cfg['gamma']
            gae = reward + gamma*value - old_v + gamma*cfg['gae_lambda']*gae
            rows.append((x, act, logp, gae, gae+old_v))
            value = old_v
    x, actions, old_lp, adv, returns = map(torch.stack, zip(*rows))
    for _ in range(cfg['n_epochs']):
        for i in torch.randperm(len(rows)).split(cfg['batch_size']):
            dist = model.distribution(x[i])
            ratio = (dist.log_prob(actions[i])-old_lp[i]).exp()
            a = adv[i]
            if len(i) > 1:
                a = (a-a.mean())/(a.std()+1e-8)
            clip = cfg['clip_range']
            objective = torch.minimum(ratio*a, ratio.clamp(1-clip, 1+clip)*a)
            value_loss = (model.critic(x[i]).flatten()-returns[i]).square().mean()
            loss = -objective.mean()+0.5*value_loss-cfg['ent_coef']*dist.entropy().mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.5, error_if_nonfinite=True)
            opt.step()


def train(api, root, domain, stage, seed, limit):
    cfg = settings(domain, stage)
    target = root / (stage+'.pt')
    if target.exists():
        raise FileExistsError(target)
    torch.manual_seed(seed)
    model = Policy(domain, stage)
    opt = torch.optim.Adam(model.parameters(), lr=cfg['learning_rate'], eps=1e-5)
    experts = [load(root, domain, name) for name in STAGES[:2]] if model.selector else []
    n = cfg['workers']
    variant = 'pn_residual' if stage.endswith('pn_residual') else 'pure'
    envs = [Episode(api.make_training_env(domain, variant, band='train',
                    scenario_seed=seed+i), experts) for i in range(n)]
    obs = [e.reset(seed+i) for i,e in enumerate(envs)]
    steps = decisions = updates = 0
    try:
        while steps < limit:
            trajectories = [[] for _ in envs]
            with torch.no_grad():
                for _ in range(cfg['n_steps']):
                    size = min(n, (limit-steps+cfg['window_steps']-1)//cfg['window_steps'])
                    x = model.normalize(obs[:size], update=True)
                    dist = model.distribution(x)
                    actions = dist.sample()
                    lp = dist.log_prob(actions)
                    values = model.critic(x).flatten()
                    for i, action in enumerate(actions.numpy()):
                        e = envs[i]
                        reward, done, used = e.advance(action, min(cfg['window_steps'], limit-steps))
                        trajectories[i].append((x[i],actions[i],lp[i],values[i],reward,done))
                        steps += used
                        decisions += 1
                        obs[i] = e.reset() if done else e.features()
                    if steps == limit:
                        break
                bootstrap = model.critic(model.normalize(obs)).flatten()
            update(model, opt, cfg, trajectories, bootstrap)
            updates += 1
            report = dict(domain=domain, stage=stage, seed=seed,
                          environment_steps=steps, decisions=decisions, updates=updates,
                          workers=n, input_dim=model.mean.numel(), target=limit)
            print(json.dumps(report), flush=True)
            tmp = target.with_suffix('.tmp')
            torch.save(dict(**report, model=model.state_dict(), config=cfg), tmp)
            tmp.replace(root / (stage+'.latest'))
        (root / (stage+'.latest')).replace(target)
        target.with_suffix('.json').write_text(json.dumps(dict(**report, config=cfg), indent=2))
    finally:
        for e in envs:
            e.env.close()


def evaluate(api, root, domain, stage, split, count):
    model = load(root, domain, stage)
    experts = [load(root, domain, name) for name in STAGES[:2]] if model.selector else []
    variant = 'pn_residual' if stage.endswith('pn_residual') else 'pure'
    rows = []
    for i in range(count):
        env = api.make_test_env(domain, variant, band=split, case_id=i)
        episode = Episode(env, experts)
        try:
            x = episode.reset()
            initial = episode.info['initial_sha256']
            length = 0
            while True:
                _, done, used = episode.advance(model.predict(x), settings(domain,stage)['window_steps'])
                length += used
                if done:
                    break
                x = episode.features()
            rows.append(dict(case_id=i, initial_sha256=initial, steps=length,
                             goal=bool(episode.info['done_goal'])))
        finally:
            env.close()
    result = dict(domain=domain, stage=stage, split=split, cases=count,
                  gr=sum(row['goal'] for row in rows)/count)
    print(json.dumps(result))
    (root / f'{stage}_{split}_{count}.json').write_text(json.dumps(dict(**result, rows=rows),indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['train', 'evaluate'])
    parser.add_argument('--domain', required=True, choices=tuple(CONFIG))
    parser.add_argument('--stage', choices=('all', 'sdrl')+STAGES, default='all')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--limits', nargs='+', type=int, metavar='N')
    parser.add_argument('--split', choices=['train','test'])
    parser.add_argument('--cases', type=int, choices=range(1,1001), metavar='1..1000', default=1000)
    args = parser.parse_args()
    torch.set_num_threads(1)
    api = importlib.import_module('frozen_expert_'+args.domain+'_env')
    root = args.out / args.domain / 'paper'
    if args.mode == 'train' and args.split == 'test':
        parser.error('Training uses the train split only')
    stages = STAGES if args.stage=='all' else STAGES[:3] if args.stage=='sdrl' else (args.stage,)
    if args.mode == 'train':
        requested = stages[:3] if args.stage == 'all' else stages
        budget = budget_for('gym_' + args.domain)
        targets = dict(pure=budget['pure_rl'], pn_residual=budget['residual_rl'],
                       sdrl_nn=budget['sdrl_nn'], standalone_pure=budget['standalone_each'],
                       standalone_pn_residual=budget['standalone_each'])
        component = len(requested) == 1 and not args.stage.startswith('standalone_')
        values = collect(parser, requested, args.limits,
                         defaults=[targets[stage] for stage in requested],
                         expected_total=None if component else budget['sdrl_total'])
        if component and values[0] > budget['sdrl_total'] - 2:
            parser.error('A component budget must leave positive budgets for the other two stages.')
        limits = dict(zip(requested, values))
        root.mkdir(parents=True, exist_ok=True)
    elif args.limits is not None:
        parser.error('Training inputs are not used for evaluation')
    for stage in stages:
        if args.mode == 'train':
            if stage not in limits:
                actual_total = sum(json.loads((root/(key+'.json')).read_text())['environment_steps']
                                   for key in STAGES[:3])
                if actual_total != budget['sdrl_total']:
                    parser.error('Completed SDRL stages do not match the configured total budget.')
                limits[stage] = budget['standalone_each']
            train(api, root, args.domain, stage, args.seed, limits[stage])
        else:
            evaluate(api, root, args.domain, stage, args.split or "test", args.cases)


if __name__ == '__main__':
    main()
