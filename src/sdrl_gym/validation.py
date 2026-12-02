"""Validate the shared-reward recipe before creating outputs or starting training."""
from pathlib import Path
import json
from .physics import PN_CONFIG

def validate_lowlevel_config(cfg):
    if cfg['domain'] not in PN_CONFIG:raise ValueError('Unknown domain')
    if cfg['reward_variant']!='pure':raise ValueError('Both experts must use the Pure reward')
    if cfg['variant'] not in ('pure','pn_residual'):raise ValueError('Unknown expert role')
    if cfg['action_structure']!=('direct' if cfg['variant']=='pure' else 'pn_residual'):
        raise ValueError('Expert role does not match its action structure')
    if cfg['train_band']!=cfg['development_band'] or cfg['train_band']!='medium':
        raise ValueError('The released training/development protocol uses Medium')
    if cfg['pn_config']!=PN_CONFIG[cfg['domain']]:raise ValueError('PN recipe mismatch')
    if cfg['physical_budget']<1 or cfg['n_envs']<1:raise ValueError('Invalid training budget')
    if len(cfg['worker_seeds'])<cfg['n_envs']:raise ValueError('Missing scenario worker seeds')
    if cfg['selection']!='fixed_final_budget':raise ValueError('Use the fixed final checkpoint')
    if cfg.get('smoke_only',False):raise ValueError('Use --smoke to create an explicitly marked integration run')
    if cfg.get('start_method','spawn')!='spawn':raise ValueError('This portable release uses spawn workers')
    p=cfg['ppo']
    if p['n_steps']<2 or p['batch_size']<2:raise ValueError('PPO rollout and batch must exceed one')

def validate_gate_config(cfg,preflight=False):
    if cfg['domain'] not in PN_CONFIG:raise ValueError('Unknown domain')
    if cfg.get('gate_reward_variant')!='pure_original_shaping_on_complete_applied_action':
        raise ValueError('SDRL must use the shared Pure reward')
    if cfg['train_support']!=cfg['development_support'] or cfg['train_support']!='medium':
        raise ValueError('SDRL training and development must use Medium')
    if cfg['method']!='discrete_gate':raise ValueError('The released SDRL trainer uses a categorical two-expert gate')
    if cfg['input'] not in ('state','state_actions','full') or cfg['period']<1:
        raise ValueError('Invalid high-level features or decision period')
    if cfg['physical_budget']<1 or cfg['n_envs']<1:raise ValueError('Invalid SDRL budget')
    for key in ['scenario_worker_seeds','noise_worker_seeds']:
        if len(cfg[key])<cfg['n_envs']:raise ValueError('Missing '+key)
    p=Path(cfg['experts_manifest'])
    if not p.is_file():
        raise FileNotFoundError('Train and register both shared-reward experts first: '+str(p))
    manifest=json.loads(p.read_text(encoding='utf-8'))
    if manifest.get('training_reward')!='pure':raise ValueError('Expert manifest must declare the shared Pure reward')
    roles=manifest['domains'][cfg['domain']]
    if set(roles)!= {'pure','pn_residual'}:raise ValueError('Both expert roles are required')
    if any(row.get('training_reward')!='pure' for row in roles.values()):raise ValueError('Expert training reward mismatch')
    if not preflight and manifest.get('integration_smoke_only',False):
        raise ValueError('Smoke experts are permitted only for an explicit SDRL --preflight')
