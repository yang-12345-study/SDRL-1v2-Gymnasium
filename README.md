# SDRL 1-vs-2: Gymnasium Training

Training code for **3D kinematic** and **Aero dynamic** 1-vs-2 reach-avoid tasks. The complete two-stage pipeline contains Pure and PN residual low-level experts, followed by an SDRL high-level expert selector.

**Pure, PN residual, and the SDRL environment use the same Pure reward function.** The low-level policies differ in action parameterization: direct full control versus external PN plus a learned residual. This is the current shared-reward training version.

| Domain | Low-level observation | Low-level action | Default SDRL observation | SDRL action |
|---|---:|---:|---:|---|
| 3D kinematic | 28 | 2 | 34 | Select Pure or PN residual |
| Aero dynamic | 38 | 2 | 44 | Select Pure or PN residual |

The default SDRL input concatenates the physical observation, both experts' complete normalized actions, and their action difference: `state + pure_action + residual_complete_action + action_difference`. The selector acts every 5 physical steps; each expert is evaluated again at every physical step. PN is composed once before the residual expert's complete action reaches the selector.

## Install

Python 3.11 is recommended; Python 3.10-3.12 is supported.

```bash
git clone https://github.com/yang-12345-study/SDRL-1v2-Gymnasium.git
cd SDRL-1v2-Gymnasium
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell:
# .venv/Scripts/Activate.ps1
python -m pip install -r requirements-env.txt
python -m pip install torch
python -m pip install -r requirements-training.txt
python -m pip install -e '.[test]'
```

The released training runners use CPU inference/optimization and one Torch thread per process. Choose a PyTorch build appropriate for your machine. Parallel environment workers use `spawn` on Windows and Linux. All commands below run from the repository root, with no external server directory required.

## 1. Train the low-level experts

For 3D, seed 0:

```bash
python -m sdrl_gym.train_lowlevel --config configs/lowlevel/3d_pure_s0.json
python -m sdrl_gym.train_lowlevel --config configs/lowlevel/3d_pn_residual_s0.json
```

For Aero, seed 0:

```bash
python -m sdrl_gym.train_lowlevel --config configs/lowlevel/aero_pure_s0.json
python -m sdrl_gym.train_lowlevel --config configs/lowlevel/aero_pn_residual_s0.json
```

Configurations for seeds 0, 1, and 2 are included for both domains and expert roles. Each formal low-level run has a 5,000,000-physical-step target, four environments, and two 256-unit hidden layers for the actor and critic. Within each domain/seed, the two roles share reward parameters, PPO settings, configured random streams, and budget. Their realized trajectories can differ because their control structures differ.

Outputs include periodic/final SB3 models (including optimizer state), matching VecNormalize files, worker episode records, unfinished tails, development results, recovery/RNG snapshots, source hashes, and actual step counts. `--output PATH` selects a new output directory; an existing directory is rejected.

## 2. Freeze and register an expert pair

The selector requires the correct model-normalizer pairs. Registration verifies completed training, action roles, shared reward, file hashes, and successful save/load checks.

```bash
python -m sdrl_gym.register_experts --domain 3d \
  --pure-run outputs/lowlevel/3d_pure_s0 \
  --residual-run outputs/lowlevel/3d_pn_residual_s0 \
  --output assets/3d_experts_s0.json

python -m sdrl_gym.register_experts --domain aero \
  --pure-run outputs/lowlevel/aero_pure_s0 \
  --residual-run outputs/lowlevel/aero_pn_residual_s0 \
  --output assets/aero_experts_s0.json
```

The backslashes above are Bash line continuations. On PowerShell, put each command on one line. Registration uses relative paths from the manifest to the completed run files and does not change the original runs. Use a new manifest filename for a new pair.

During SDRL training, expert parameters are frozen, inference is deterministic, and each expert's observation normalization statistics are read-only. Expert file hashes, policy tensors, and normalizer statistics are checked again after training.

## 3. Train SDRL

```bash
python -m sdrl_gym.train_sdrl --config configs/sdrl/3d_s0.json
python -m sdrl_gym.train_sdrl --config configs/sdrl/aero_s0.json
```

Each configuration selects the corresponding registered pair. Change `experts_manifest` explicitly to use a different pair. The default categorical PPO selector has two 256-unit hidden layers, a decision period of five physical steps, and a 5,000,000-physical-step target. The input options are `state`, `state_actions`, and `full`; the provided primary configurations use `full`.

The trainer records physical steps separately from selector decisions, completed episodes, unfinished episode tails, expert usage, switches, optimizer steps, checkpoints, and independent Medium development evaluations. Physical budgets finish at a complete rollout/update boundary; actual overshoot is recorded. The final checkpoint is preselected by budget, with no Hard-test checkpoint selection.

## Short integration checks

These commands execute actual PPO updates at small budgets and explicitly label outputs as integration-only:

```bash
python -m sdrl_gym.train_lowlevel --config configs/lowlevel/3d_pure_s0.json --smoke --output outputs/check_3d_pure
python scripts/smoke_pipeline.py --output outputs/two_stage_check --gate-workers 1
# Also exercise four spawned selector workers:
python scripts/smoke_pipeline.py --output outputs/two_stage_spawn_check --gate-workers 4
```

The complete check trains all four low-level role/domain combinations, verifies save/load, registers smoke-only expert pairs, and performs real SDRL updates in both domains while checking frozen expert integrity. Smoke experts are rejected by formal SDRL runs; they are accepted only by explicit `--preflight` runs.

## Environment API

```python
import numpy as np
from frozen_expert_3d_env import make_training_env

env = make_training_env(variant="pn_residual", band="medium", scenario_seed=0)
try:
    obs, info = env.reset(seed=0)
    obs, reward, terminated, truncated, info = env.step(np.zeros(2, np.float32))
finally:
    env.close()
```

For Aero, import `make_training_env` from `frozen_expert_aero_env`. Both factories expose `pure` and `pn_residual`, with shared reward parameters. Training observations are scaled raw physics features; policy running normalization is provided by the training runner.

## Validation and documentation

```bash
python -m pytest -q
python -m frozen_expert_3d_env.verify
python -m frozen_expert_aero_env.verify
```

- [Training protocol and hyperparameters](docs/training_protocol.md)
- [Reward and action contracts](docs/reward_and_actions.md)
- [Runtime and checkpoint semantics](docs/runtime.md)
- [Files and entry points](docs/file_guide.md)
- [Source provenance](docs/source_provenance.json)
- [Release verification](docs/validation/release_checks.json)

The source is adapted from the project's existing low-level and SDRL training runners; the changes needed for this portable shared-reward release are described in the provenance manifest. Historical weights and results retain their historical training identity. This code release does not claim that historical residual weights were trained with the newly shared reward. Full-budget new experiments are separate from the short release checks.
