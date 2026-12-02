# Shared reward and action composition

Pure and PN residual use exactly the same reward parameters in both 3D and Aero. The public environment factories and training physics bridge select the Pure reward; training configuration validation rejects a different reward variant.

| Shared Pure shaping parameter | Value |
|---|---:|
| progress_w | 2.4 |
| goal_time_w | 1500 |
| align_w | 1.1 |
| danger_w | 0.4 |
| safety_w | 0.10 |
| step_cost | 0.08 |

Other shaping and terminal terms use the same corresponding domain defaults for both roles. The full reward, including terminal success/failure and control/jerk terms, is computed by the domain physics source. Rewards from two different trajectories need not have equal values. The equality contract is: the same domain state, applied complete control, and transition produce the same reward under both role interfaces.

Pure directly supplies two normalized complete control coordinates. PN residual predicts two residual coordinates; the original domain-specific PN command and scaled residual are combined once, normalized by structural acceleration limits, converted to float32, and applied by the physical environment with its original limits.

| PN parameter | 3D | Aero |
|---|---:|---:|
| N | 3 | 3 |
| PN clipping ratio | 1.0 | 0.60 |
| Residual ratio | 0.35 | 0.60 |

SDRL receives both experts' complete actions. Selecting the residual expert does not apply PN a second time. The SDRL environment always uses the Pure reward on the actually applied complete action. Expert observation normalizers are independent and frozen; the selector has its own running normalizer.

N0 configurations have no observation corruption. The included optional observation-noise utility preserves the prior measured-neural-input contract: PN reads the true executor core state, while any enabled measurement noise applies to neural observations. It does not claim that PN observes the same corrupted measurements.
