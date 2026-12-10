# Parameters of the reported Gymnasium models

This page lists the environment, observation, training and baseline parameters of the Gym 3D kinematic
and Gym Aero dynamic models reported in the paper. Each entry names the file in this
repository that implements it. The PPO settings of every published checkpoint are also stored in
machine-readable form in [`paper_checkpoints.json`](paper_checkpoints.json), read directly from the
checkpoint files under [`weights/`](../weights/README.md).

Notation: Kin. = Gym 3D kinematic, Aero = Gym Aero dynamic. Pure RL is the direct-control expert
(`expert0`), Residual RL is the PN-plus-residual expert (`expert1`), SDRL-NN is the neural selector (`nn`).

Paths below are relative to the repository root. `<env>` stands for `frozen_expert_3d_env` (Kin.) or
`frozen_expert_aero_env` (Aero); `<model1>` stands for
`env/3d/model1_pursuit_evasion_gym_3d_pure_rl_v2_updated.py` (Kin.) or
`env/3d_aero/model1_pursuit_evasion_gym_3d_pure_rl_aero_h2500_aligned.py` (Aero).

See the [release alignment record](release_alignment.md) for manuscript requirements and
the differences from these released artifacts.

## Environment settings

Ranges are sampled uniformly. The table shows the expert train set and test set. The selector
uses a distinct development support within the train-set role, as recorded in the alignment record.

| Parameter | Train set: expert support | Test set |
|---|---|---|
| Difficulty factor $`d`$ (Kin.) | 0.86–0.94 | 1.00–1.08 |
| Difficulty factor $`d`$ (Aero) | 1.05–1.15 | 1.22–1.32 |
| Initial heading offset $`\lvert\psi_0\rvert`$ | 10°–45° | 45°–75° |
| Interceptor forward position $`p_x`$ (m) | 3,000–3,800 | 3,800–4,500 |
| Goal forward position $`g_x`$ (m) | 7,500–8,500 | 8,500–9,500 |

| Fixed parameter | Value |
|---|---|
| Evader lateral / vertical offset (m) | [−1500, 1500] |
| Interceptor formation center offset (m) | [−400, 400] |
| Interceptor formation half-span (m) | [800, 1700] |
| Initial evader speed (m/s) | 200 |
| Initial interceptor speed (m/s) | 150 $`d`$ |
| Number of interceptors | 2 |
| Goal / capture radius (m) | 20 / 80 |
| Boundary radius (m) | 12,000 |
| Episode time limit (s) | 100 (2,000 steps of 0.05 s) |
| Interceptor guidance | PN, $`N = 3`$ |

| Where in the code | |
|---|---|
| train-set supports and test set ranges, formation offsets, goal radius 20 m | `BANDS`, `sample_scenario`, `make_env` in `src/<env>/_frozen/source/sns_base_env.py` |
| Speeds, capture and boundary radius, time step, acceleration limits | parameter dataclass in `src/<env>/_frozen/source/<model1>` |
| Interceptor PN, $`N = 3`$ | `src/<env>/_frozen/pn_control.py` |
| Fixed train-set supports and test set case banks (1,000 cases each) | `src/<env>/data/banks/` |

The source file keeps a default goal radius of 300 m; the scenario wrapper sets it to 20 m
(`set_goal_r(20.0)`), which is the value used for all reported models. In Aero, ground contact
(altitude < 0) terminates the episode.

## Observation space

$`o^{\mathrm{Kin}}_t = o_{\mathrm{base}} \in \mathbb{R}^{28}`$ and
$`o^{\mathrm{Aero}}_t = (o_{\mathrm{base}}, o_{\mathrm{aux}}) \in \mathbb{R}^{38}`$, built in `_update_obs`
of `src/<env>/_frozen/source/<model1>`.

For $`j \in \{g, p_1, p_2\}`$: $`\mathbf r_j = \mathbf p_j - \mathbf p_e`$,
$`\Delta\mathbf v_j = \mathbf v_j - \mathbf v_e`$, $`d_j = \lVert \mathbf r_j \rVert`$, with
$`\mathbf v_g = \mathbf 0`$ for the fixed goal, and

```math
\boldsymbol\ell_j = \frac{\mathbf r_j}{\max(d_j, 10^{-4})},\qquad
\dot d_j = \frac{\mathbf r_j^\top \Delta\mathbf v_j}{\max(d_j, 10^{-4})},\qquad
\dot{\boldsymbol\ell}_j = \frac{\Delta\mathbf v_j - \dot d_j\,\boldsymbol\ell_j}{\max(d_j, 20\ \mathrm{m})}.
```

Positive $`\dot d_j`$ means increasing separation. LOS vectors are in world order $`(x, y, z)`$; the vertical
axis is $`y`$ in Kin. and $`z`$ in Aero. $`L = 10{,}000`$ m. Channel subscripts $`y, z`$ denote pitch and yaw.

| Index | Quantity | Entry |
|---|---|---|
| 1 | Goal distance | $`d_g / L`$ |
| 2 | Goal radial range rate | $`\dot d_g`$ / (400 m/s) |
| 3–5 | Goal LOS unit vector | $`\boldsymbol\ell_g`$ |
| 6–8 | Goal LOS-rate vector | $`\dot{\boldsymbol\ell}_g`$ / (0.1 s⁻¹) |
| 9 | Interceptor 1 distance | $`d_{p_1} / L`$ |
| 10 | Interceptor 1 radial range rate | $`\dot d_{p_1}`$ / (400 m/s) |
| 11–13 | Interceptor 1 LOS unit vector | $`\boldsymbol\ell_{p_1}`$ |
| 14–16 | Interceptor 1 LOS-rate vector | $`\dot{\boldsymbol\ell}_{p_1}`$ / (0.1 s⁻¹) |
| 17 | Interceptor 2 distance | $`d_{p_2} / L`$ |
| 18 | Interceptor 2 radial range rate | $`\dot d_{p_2}`$ / (400 m/s) |
| 19–21 | Interceptor 2 LOS unit vector | $`\boldsymbol\ell_{p_2}`$ |
| 22–24 | Interceptor 2 LOS-rate vector | $`\dot{\boldsymbol\ell}_{p_2}`$ / (0.1 s⁻¹) |
| 25 | Evader pitch | $`\theta_e / \pi`$ |
| 26 | Evader yaw | $`\psi_e / \pi`$ |
| 27 | Achieved pitch acceleration | $`a_{e,y}`$ / (100 m/s²) |
| 28 | Achieved yaw acceleration | $`a_{e,z}`$ / (100 m/s²) |

Aero appends ten entries:

| Index | Quantity | Entry |
|---|---|---|
| 29 | Evader speed | $`V_e`$ / (200 m/s) |
| 30 | Evader air density | $`\rho_{\mathrm{air},e} / \rho_{\mathrm{air},0}`$, $`\rho_{\mathrm{air},0} = 1.225`$ kg/m³ |
| 31 | Available pitch acceleration | $`a^{\max}_{e,y} / 100`$ |
| 32 | Available yaw acceleration | $`a^{\max}_{e,z} / 100`$ |
| 33 | Interceptor 1 speed | $`V_{p_1} / [150 \max(0.55, d)]`$ |
| 34 | Interceptor 2 speed | $`V_{p_2} / [150 \max(0.55, d)]`$ |
| 35 | Interceptor 1 acceleration authority | $`a^{\max}_{p_1,y} / 80`$ |
| 36 | Interceptor 2 acceleration authority | $`a^{\max}_{p_2,y} / 80`$ |
| 37 | Evader lateral position | $`[\mathbf p_e]_y / L`$ |
| 38 | Evader altitude error | $`([\mathbf p_e]_z - 2500\ \mathrm{m}) / L`$ |

$`a^{\max}`$ is the currently available acceleration and $`d`$ the scene difficulty factor.

**Pure RL and Residual RL** both receive $`o_t`$ in the order above, each through its own frozen observation
normalizer (`original_normalizer.pkl`). Pure RL outputs the complete command $`\mathbf a_P(t)`$; Residual
RL outputs a residual $`\boldsymbol\delta_t`$ that is combined once with the PN command into the complete
command $`\mathbf a_R(t)`$. The PN command is not part of the Residual RL input.

**SDRL selector input** at decision $`i`$: $`x_i = [o_{t_i}, \mathbf a_P(t_i), \mathbf a_R(t_i), \mathbf a_R(t_i) - \mathbf a_P(t_i)]`$, each command ordered (pitch, yaw). Built by `ExpertBank.action` and
`GateEnv.features` in `src/sdrl_gym/gate_runtime.py`. SDRL-NN uses its own normalizer
(`original_cps_nn_vecnormalize.pkl`).

| Input block | Kin. indices | Aero indices |
|---|---|---|
| Observation $`o_t`$ | 1–28 | 1–38 |
| Pure command $`\mathbf a_P(t)`$ | 29–30 | 39–40 |
| Complete Residual command $`\mathbf a_R(t)`$ | 31–32 | 41–42 |
| Difference $`\mathbf a_R(t) - \mathbf a_P(t)`$ | 33–34 | 43–44 |
| Pure RL / Residual RL input dimension | 28 | 38 |
| SDRL-NN input dimension | 34 | 44 |

PN parameters used to form $`\mathbf a_R`$ (`pn_control.py`): $`N = 3`$; PN clipping ratio 1.0 (Kin.) /
0.60 (Aero); residual ratio 0.35 (Kin.) / 0.60 (Aero).

## Training hyperparameters

Experts and their observation normalizers are frozen before selector training. SDRL-Rule reuses the same
experts and adds no PPO updates.

| Setting | Pure RL | Residual RL | SDRL-NN |
|---|---|---|---|
| Algorithm | PPO | PPO | PPO |
| Actor hidden layers | 256, 256 | 256, 256 | 256, 256 |
| Critic hidden layers | 256, 256 | 256, 256 | 256, 256 |
| Activation | Tanh | Tanh | Tanh |
| Learning rate | 3×10⁻⁴ | 3×10⁻⁴ | 3×10⁻⁴ |
| Discount $`\gamma`$ / $`\gamma_S`$ | 0.999 | 0.999 | 0.999 |
| GAE parameter (Kin.) | 0.95 | 0.95 | 0.99 |
| GAE parameter (Aero) | 0.95 | 0.95 | 0.95 |
| Minibatch size | 512 | 512 | 512 |
| Epochs per update | 10 | 10 | 10 |
| PPO clip range | 0.2 | 0.2 | 0.2 |
| Entropy coefficient | 0.01 | 0.004 | 0.01 |
| Value-loss coefficient | 0.5 | 0.5 | 0.5 |
| Maximum gradient norm | 0.5 | 0.5 | 0.5 |
| Parallel environments | 16 (Kin.) / 20 (Aero) | 64 | 16 |
| Rollout length per worker | 2,048 | 512 | 2,048 |
| Decision window (steps) | 1 | 1 | 5 |
| Training distribution | Train set: expert split | Train set: expert support | Train set: selector/development split |

- Actor and critic MLPs are separate. The Aero Pure RL learning rate decays linearly with remaining
  training progress; all other learning rates are constant.
- Observation and reward normalization use VecNormalize with clipping at 10.
- The selector chooses an expert every five environment steps (0.25 s), with $`K_t \le 5`$ at termination.
  Its rollout length counts selector decisions.

**Reward coefficients.** Symbols follow the reward definition of the paper. The "code name" column gives
the parameter in the dataclass of `src/<env>/_frozen/source/<model1>`; `make_params` in
`sns_base_env.py` sets the Pure values.

| Reward term | Code name | Pure / SDRL-NN | Residual |
|---|---|---:|---:|
| Goal reward $`B`$ | `R_GOAL` | 1,000 | 1,000 |
| Arrival-time bonus $`E`$ | `goal_time_w` | 1,500 | 500 |
| Capture / boundary penalty $`C`$ | `R_CAUGHT`, `R_OOB` | 220 | 220 |
| Ground / timeout penalty $`F`$ | `R_CRASH` (Aero), `R_TIMEOUT` | 500 | 500 |
| Remaining-distance weight $`D`$ | `timeout_dist_w` | 400 | 400 |
| Goal-progress weight | `progress_w` | 2.4 | 0.8 |
| Heading-alignment weight | `align_w` | 1.1 | 0.8 |
| Threat weight | `danger_w` | 0.4 | 2.2 |
| Separation-progress weight | `safety_w` | 0.10 | 0.55 |
| Danger-distance penalty | `danger_dist_penalty_w` | 0.5 | 1.1 |
| Per-step cost | `step_cost` | 0.08 | 0.03 |
| Acceleration cost $`\lambda_a`$ | `ctrl_cost` | 0.08 | 0.08 |
| Command-change cost $`\lambda_j`$ | `jerk_cost_w` | 0.08 | 0.08 |
| Input-square cost $`\lambda_u`$ | literal `0.01 * (uy**2 + uz**2)` in `step` | 0.01 | 0.01 |
| Goal LOS-rate penalty | `los_rate_goal_w` | 0.5 | 0.5 |
| Center-line weights ($`y, z`$) | `centerline_y_w`, `centerline_z_w` | 0.35, 0.35 | 0.35, 0.35 |
| Aero saturation cost in $`q_t`$ | `aero_sat_cost` | 0.08 | 0.08 |
| Aero energy cost in $`q_t`$ | `energy_cost` | 0.04 | 0.04 |

The Residual column is the reward the published Residual RL checkpoints (`weights/gym_*/expert1`) were
trained with. The training code in `src/sdrl_gym/` is the shared-reward release described in
[reward_and_actions.md](reward_and_actions.md): it trains both experts with the Pure column. The selector
sums environment rewards within its decision window using the Pure weights. The executable
reward definition remains in the runtime and saved configuration.

**Environment interaction steps of the published checkpoints.** Counts are underlying environment
transitions summed over workers. The SDRL total is Pure + Residual + selector; selector decisions are not
counted as individual environment steps.

| Environment | Pure RL | Residual RL | SDRL-NN selector | SDRL total / comparison budget target |
|---|---:|---:|---:|---:|
| Gym 3D | 5,013,504 | 34,000,000 | 16,015,586 | 55,029,090 |
| Gym Aero | 8,000,000 | 23,000,000 | 6,050,703 | 37,050,703 |
| MuJoCo 3D | 18,022,400 | 8,028,160 | 7,007,816 | 33,058,376 |
| MuJoCo Aero | 8,000,000 | 23,000,000 | 6,050,703 | 37,050,703 |

The total column is the equal-budget comparison target; the released baseline files do not
establish completion of that target. See [release_alignment.md](release_alignment.md).

The 3D and Aero selectors made 3,211,264 and 1,212,416 decisions, which is the step counter stored in
their checkpoint files. The MuJoCo Aero setting runs these same Aero experts and selector, so it has the
same counts.

**Configurations shipped in `configs/`.** The files in `configs/lowlevel/` and `configs/sdrl/` are the
defaults of the shared-reward training release (train-set development support, 4 workers, 5,000,000 steps); they are not the
settings of the published checkpoints. The settings of the published checkpoints are the tables above
and `paper_checkpoints.json`.

## Baseline configurations

Physical simulation step 0.05 s. The last budget-table column is the requested equal-budget
comparison target. The released baseline weights retain their actual 48M / 24M counts;
train-only selection for those historical checkpoints has not been established.

| Method | Key settings |
|---|---|
| PN-only | Navigation constant $`N = 3`$; learned residual set to zero; control period 0.05 s. |
| APF | Repulsion radius 1500 m, gain 3, direction-tracking time constant 1 s; ground repulsion below 500 m in Aero. Separate tight formation: pursuer formation offsets sampled from 300–800 m instead of 800–1700 m. |
| HJI | Approximate decomposition by pursuer and horizontal/vertical plane; 121×121×48 grid, 8 s horizon, 0.1 s prediction step. |
| Pure / Residual PPO | Trained on the train-set development support. 3D: 48M-step checkpoints, hidden layers [256, 256], MuJoCo V14 with 31-dimensional observations. Aero: 24M-step checkpoints, hidden layers [459, 459], Gym with 38-dimensional observations. Batch size 512, 10 epochs, $`\gamma = 0.999`$, GAE $`\lambda = 0.95`$, clipping range 0.2; entropy coefficients 0.01 / 0.004 for Pure / Residual. Checkpoints at 48M / 24M steps have the historical selection caveat documented in [release_alignment.md](release_alignment.md). |
| Shared-Q (DQN) | Hidden layers [256, 256], learning rate 10⁻⁴, $`\gamma = 0.999`$, batch size 256, replay capacity 10⁵; learning starts 1000, train frequency 4, gradient steps 1, target update interval 1000. Exploration $`\epsilon`$ decreases from 1 to 0.05 over the first 20% of the physical-step budget. |
| MC / SV / BM | 450 train-set development episodes per environment and seed; 80% / 20% fitting / validation split by episode. Five ExtraTrees scorers, each with 32 trees, maximum depth 14, minimum leaf size 8. MC uses member 0, SV uses majority voting, BM averages scores; MC-return discount $`\gamma = 0.999`$. |
| Hard MoE | State-only input and discrete expert selection using PPO; actor / critic hidden layers [256, 256]. |
| HRL | Full augmented input; PPO jointly selects the expert and a duration from {1, 5, 10, 20} physical steps; actor / critic hidden layers [256, 256]. |

Common settings of the expert-selection baselines: Shared-Q, MoE and HRL are trained on the train-set development support with a
nominal budget of 5M physical steps per seed, three seeds, fixed-budget final checkpoints. They use the
original frozen Gym experts (`weights/gym_*/expert0`, `expert1`) with their frozen normalizers. The fixed
selection window is $`H = 5`$ (0.25 s), except for HRL's variable duration. MoE / HRL use PPO with learning
rate 3×10⁻⁴, $`\gamma = 0.999`$, GAE $`\lambda = 0.95`$, clipping range 0.2, entropy coefficient 0.01, four
parallel environments, rollout length 512 per environment, batch size 512 and 10 epochs.

Published baseline parameters in this repository: `weights/baselines/aero_pure_24M` (24,002,560 steps,
20 workers × 2,048) and `weights/baselines/aero_residual_24M` (24,018,944 steps, 64 workers × 512). The 3D
PPO baselines are in the [MuJoCo repository](https://github.com/yang-12345-study/SDRL-1v2-MuJoCo) under
`weights/baselines/`.

The rule-extraction settings and the frozen rules are documented in the MuJoCo
repository under [`llm_rules/`](https://github.com/yang-12345-study/SDRL-1v2-MuJoCo/tree/main/llm_rules).
