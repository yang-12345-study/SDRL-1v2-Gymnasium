# SDRL 1-vs-2: Gymnasium

**[Project website: videos, trajectories, model parameters and LLM rules](https://yang-12345-study.github.io/SDRL-MuJoCo-RealRobot-Videos/)**

Gymnasium environments, training code and published model parameters for the **Gym 3D kinematic** and
**Gym Aero dynamic** 1-vs-2 reach-avoid tasks of SDRL. An evader must reach a goal while two pursuers
guided by proportional navigation (PN) try to capture it. SDRL combines two frozen low-level experts with
a high-level selector:

- **Pure RL** (`expert0`): a PPO policy that outputs the complete control command.
- **Residual RL** (`expert1`): a PPO policy that outputs a residual added once to a PN command.
- **SDRL-NN** (`nn`): a PPO selector that picks one of the two experts every 5 physical steps (0.25 s).
- **SDRL-Rule**: a frozen rule that replaces SDRL-NN; it is published in the
  [MuJoCo repository](https://github.com/yang-12345-study/SDRL-1v2-MuJoCo/tree/main/llm_rules/frozen_rules).

This repository publishes parameters and settings only; it contains no evaluation results.

The [manuscript protocol and release alignment record](docs/release_alignment.md) distinguishes
train/test roles, the requested 1,000-case rule sets and extended selector inputs from the
actual archived runs and checkpoints. It also records the baseline-selection limitation.

## What is in this repository

| Path | Content |
|---|---|
| [`weights/`](weights/README.md) | Parameters of the reported models: the two experts and SDRL-NN for Gym 3D and Gym Aero, and the two single-policy Aero PPO baselines. Each model as plain numpy arrays (`weights.npz` + `model.json`) and as the original training checkpoint and normalizer. |
| [`docs/paper_parameters.md`](docs/paper_parameters.md) | All settings of the reported models: scene ranges, observation layout, released selector input, PPO settings, reward coefficients, interaction steps, baseline configurations. Each entry names the source file that implements it. |
| [`docs/paper_checkpoints.json`](docs/paper_checkpoints.json) | The PPO settings and interaction counts of every published checkpoint, read from the checkpoint files. |
| `src/frozen_expert_3d_env/`, `src/frozen_expert_aero_env/` | The two environments: original physics, scenario sampler (train-set supports and test set), PN control, and fixed case banks with 1,000 cases per source support. |
| `src/sdrl_gym/` | Training code: low-level experts (`train_lowlevel.py`), expert registration (`register_experts.py`), selector (`train_sdrl.py`), frozen-expert runtime and selector features (`gate_runtime.py`). |
| `configs/lowlevel/`, `configs/sdrl/` | Training configurations of the shared-reward code release (see the note below). |
| `scripts/`, `tests/` | Short end-to-end integration check and unit tests. |
| [`docs/`](docs/file_guide.md) | Training protocol, reward and action contracts, runtime semantics, file guide, source provenance, release checks. |

## Reported models at a glance

| Model | Directory | Input | Output | Hidden layers | Training data | Environment steps |
|---|---|---:|---|---|---|---:|
| Gym 3D Pure RL | `weights/gym_3d/expert0` | 28 | 2 continuous | 256, 256 | Train set: expert split | 5,013,504 |
| Gym 3D Residual RL | `weights/gym_3d/expert1` | 28 | 2 continuous (residual) | 256, 256 | Train set: expert split | 34,000,000 |
| Gym 3D SDRL-NN | `weights/gym_3d/nn` | 34 | 1 of 2 experts | 256, 256 | Train set: selector/development split | 16,015,586 |
| Gym Aero Pure RL | `weights/gym_aero/expert0` | 38 | 2 continuous | 256, 256 | Train set: expert split | 8,000,000 |
| Gym Aero Residual RL | `weights/gym_aero/expert1` | 38 | 2 continuous (residual) | 256, 256 | Train set: expert split | 23,000,000 |
| Gym Aero SDRL-NN | `weights/gym_aero/nn` | 44 | 1 of 2 experts | 256, 256 | Train set: selector/development split | 6,050,703 |
| Aero Pure PPO baseline | `weights/baselines/aero_pure_24M` | 38 | 2 continuous | 459, 459 | Train set: selector/development split | 24,002,560 |
| Aero Residual PPO baseline | `weights/baselines/aero_residual_24M` | 38 | 2 continuous (residual) | 459, 459 | Train set: selector/development split | 24,018,944 |

SDRL total interaction steps (Pure + Residual + selector): **55,029,090** (Gym 3D) and **37,050,703**
(Gym Aero). The selectors made 3,211,264 and 1,212,416 decisions. The MuJoCo Aero setting runs the same
Aero experts and selector inside MuJoCo, so it has the same counts. SDRL-Rule reuses the frozen experts
and adds no reinforcement-learning steps.

### Interaction budget and comparison target

| Environment | Pure RL | Residual RL | SDRL-NN selector | SDRL total / comparison budget target |
|---|---:|---:|---:|---:|
| Gym 3D | 5,013,504 | 34,000,000 | 16,015,586 | 55,029,090 |
| Gym Aero | 8,000,000 | 23,000,000 | 6,050,703 | 37,050,703 |
| MuJoCo 3D | 18,022,400 | 8,028,160 | 7,007,816 | 33,058,376 |
| MuJoCo Aero | 8,000,000 | 23,000,000 | 6,050,703 | 37,050,703 |

The first three columns are recorded environment interactions for the released SDRL components.
The last column is their sum and the requested equal-budget target for comparison methods.
It does not relabel the released 48M / 24M baseline checkpoints as runs trained to that target;
their actual counts and backend remain in the checkpoint manifests and the
[release alignment record](docs/release_alignment.md).

### Main settings

| Item | Value |
|---|---|
| Scenes | separate train-set supports and a test set of difficulty factor, heading offset, interceptor and goal distance; goal radius 20 m, capture radius 80 m, boundary 12 km, 100 s limit, 2 interceptors with PN $N = 3$ |
| Expert input | 28 values (Gym 3D) or 38 values (Gym Aero): goal and both interceptors as range, range rate, LOS vector and LOS rate, plus attitude and realized acceleration; Aero adds speed, air density, available accelerations, interceptor speeds and authority, lateral position and altitude error |
| Selector input | expert input + Pure command (2) + complete Residual command (2) + their difference (2) = 34 / 44 |
| PPO, Pure RL | lr 3×10⁻⁴ (linear decay in Aero), γ 0.999, GAE 0.95, 16 / 20 workers × 2,048, batch 512, 10 epochs, clip 0.2, entropy 0.01 |
| PPO, Residual RL | lr 3×10⁻⁴, γ 0.999, GAE 0.95, 64 workers × 512, batch 512, 10 epochs, clip 0.2, entropy 0.004 |
| PPO, SDRL-NN | lr 3×10⁻⁴, γ 0.999, GAE 0.99 (3D) / 0.95 (Aero), 16 workers × 2,048 decisions, batch 512, 10 epochs, clip 0.2, entropy 0.01, decision window 5 steps |
| Normalization | separate VecNormalize per model, clipping at 10; expert normalizers frozen during selector training |
| PN for Residual RL | $N = 3$; clipping ratio 1.0 / 0.60, residual ratio 0.35 / 0.60 (3D / Aero) |

Full tables, with the code location of every value, are in
[`docs/paper_parameters.md`](docs/paper_parameters.md).

### Published checkpoints and the shipped training configurations

The training code in `src/sdrl_gym/` and the files in `configs/` are the **shared-reward code release**:
both experts use the Pure reward, all models use the train-set development support with 4 workers for 5,000,000 steps. These
defaults are **not** the settings of the published checkpoints, which differ in training distribution,
worker count, rollout length, entropy coefficient and the Residual reward. To reproduce or inspect a
published model, use the settings in [`docs/paper_parameters.md`](docs/paper_parameters.md) and
[`docs/paper_checkpoints.json`](docs/paper_checkpoints.json).

## Using the published parameters

Each directory under `weights/` contains:

- `weights.npz` + `model.json`: layer weights, biases and observation-normalization statistics as plain
  arrays, with layer sizes and activations. Enough to run the policy with numpy alone: normalize the
  input, then apply the dense layers.
- `original_model.zip` / `original_cps_nn.zip` and the matching `.pkl`: the untouched Stable-Baselines3
  checkpoint and VecNormalize file.

Selector output 0 selects `expert0` (Pure RL), output 1 selects `expert1` (Residual RL). The selector input
is built from the expert observation and both experts' complete commands, as in `src/sdrl_gym/gate_runtime.py`.
`weights/SHA256SUMS` covers every file.

## Install

Python 3.11 is recommended; Python 3.10–3.12 is supported.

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

The training runners use CPU inference / optimization and one Torch thread per process. Parallel
environment workers use `spawn` on Windows and Linux. All commands below run from the repository root.

## Training pipeline (shared-reward release)

### 1. Train the low-level experts

```bash
python -m sdrl_gym.train_lowlevel --config configs/lowlevel/3d_pure_s0.json
python -m sdrl_gym.train_lowlevel --config configs/lowlevel/3d_pn_residual_s0.json
python -m sdrl_gym.train_lowlevel --config configs/lowlevel/aero_pure_s0.json
python -m sdrl_gym.train_lowlevel --config configs/lowlevel/aero_pn_residual_s0.json
```

Configurations for seeds 0, 1 and 2 are included for both domains and expert roles. Within each
domain / seed the two roles share reward parameters, PPO settings, configured random streams and budget.
Outputs include periodic / final models with optimizer state, matching VecNormalize files, episode
records, development results, RNG snapshots, source hashes and actual step counts. `--output PATH`
selects a new output directory; an existing directory is rejected.

### 2. Freeze and register an expert pair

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

The backslashes are Bash line continuations; on PowerShell put each command on one line. Registration
verifies completed training, action roles, shared reward, file hashes and save / load checks. During
selector training expert parameters are frozen, inference is deterministic and expert normalization
statistics are read-only; they are checked again after training.

### 3. Train the SDRL selector

```bash
python -m sdrl_gym.train_sdrl --config configs/sdrl/3d_s0.json
python -m sdrl_gym.train_sdrl --config configs/sdrl/aero_s0.json
```

The selector is a categorical PPO policy with two 256-unit hidden layers and a decision period of five
physical steps. The input options are `state`, `state_actions` and `full`; the provided configurations use
`full`. The trainer records physical steps separately from selector decisions, completed episodes,
expert usage, switches, checkpoints and train-set development evaluations. These training runners keep the test set out of optimization and checkpoint selection;
this does not establish the selection history of archived baseline checkpoints.

### Short integration checks

```bash
python -m sdrl_gym.train_lowlevel --config configs/lowlevel/3d_pure_s0.json --smoke --output outputs/check_3d_pure
python scripts/smoke_pipeline.py --output outputs/two_stage_check --gate-workers 1
python scripts/smoke_pipeline.py --output outputs/two_stage_spawn_check --gate-workers 4
```

These run real PPO updates at small budgets for all four expert / domain combinations, register
smoke-only expert pairs and train the selector in both domains. Smoke experts are rejected by formal
runs.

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

For Aero, import `make_training_env` from `frozen_expert_aero_env`. Both factories expose `pure` and
`pn_residual`. Observations are the scaled physical features listed in
[`docs/paper_parameters.md`](docs/paper_parameters.md); running normalization is applied by the training
runner.

## Validation and documentation

```bash
python -m pytest -q
python -m frozen_expert_3d_env.verify
python -m frozen_expert_aero_env.verify
```

- [Parameters of the reported models](docs/paper_parameters.md)
- [Training protocol of the shared-reward release](docs/training_protocol.md)
- [Reward and action contracts](docs/reward_and_actions.md)
- [Runtime and checkpoint semantics](docs/runtime.md)
- [Files and entry points](docs/file_guide.md)
- [Source provenance](docs/source_provenance.json)
- [Release verification](docs/validation/release_checks.json)

## Related repositories

- [SDRL-1v2-MuJoCo](https://github.com/yang-12345-study/SDRL-1v2-MuJoCo): MuJoCo 3D and planar 2D tasks,
  their model parameters, the LLM rule-extraction settings, prompts and records, and the frozen SDRL-Rule
  selectors for Gym 3D, Gym Aero and MuJoCo 2D.
- [SDRL-MuJoCo-RealRobot-Videos](https://github.com/yang-12345-study/SDRL-MuJoCo-RealRobot-Videos):
  MuJoCo 2D and physical-robot videos, and the robot implementation.
