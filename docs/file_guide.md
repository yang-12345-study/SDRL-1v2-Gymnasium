# Files and entry points

| Path | Role |
|---|---|
| src/sdrl_gym/train_lowlevel.py | PPO training for Pure and PN residual with shared reward, complete episode accounting, and checkpoints |
| src/sdrl_gym/register_experts.py | Validate completed expert runs and register model/normalizer identities |
| src/sdrl_gym/train_sdrl.py | PPO training for the frozen-expert categorical high-level selector |
| src/sdrl_gym/gate_runtime.py | Frozen expert inference, action-aware features, held choices, per-step recomputation, accounting |
| src/sdrl_gym/physics.py | Shared-reward environment bridge and single PN composition |
| src/sdrl_gym/validation.py | Configuration and expert-recipe checks |
| src/sdrl_gym/noise.py, noise_spec.json | Optional observation corruption with explicit reproducible RNG |
| src/frozen_expert_3d_env/ | Complete 28-observation kinematic environment, train/test factories, banks, and source integrity manifest |
| src/frozen_expert_aero_env/ | Complete 38-observation aerodynamic environment, train/test factories, banks, and source integrity manifest |
| configs/lowlevel/ | Two domains x two expert roles x three seeds, always Pure reward |
| configs/sdrl/ | Two domains x three seeds, explicit frozen pair paths |
| scripts/smoke_pipeline.py | Actual short expert training, registration, and SDRL training for both domains |
| tests/ | Original physics parity, shared-reward action matching, paired configurations, and smoke-expert rejection |
| weights/ | Published parameters of the reported experts, selectors and Aero PPO baselines |
| docs/paper_checkpoints.json | Published checkpoint settings, paper train/test roles, archived sampler supports and counters |
| docs/paper_parameters.md | Scene, observation, PPO, reward and baseline settings of the reported models |
| docs/source_provenance.json | Source origins and adaptation scope |
| docs/validation/ | Actual release check results |
| assets/README.md | Runtime-generated expert manifests; model files live in completed output directories |

The environment packages include original domain physics modules, scenario sampling, PN control, fixed-case initial hashing, and three 1,000-case banks per domain. Everything needed by the two-stage code is local after installation. MuJoCo assets and external-server schedulers are not dependencies of this Gymnasium release.
