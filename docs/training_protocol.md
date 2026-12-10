# Training protocol

This release trains Pure and PN residual experts with identical Pure reward parameters, then trains a categorical SDRL selector over a frozen pair. Three seeds (0, 1, 2) are configured in each domain. The code release uses the train-set development support; the historical experts were trained on a different support. The [release alignment record](release_alignment.md) maps the source identifiers and distinguishes the manuscript protocol from these artifacts.

| Setting | Low-level Pure / PN residual | SDRL |
|---|---|---|
| Training support | Train set: development support | Train set: development support |
| Development support | Train set: development support | Train set: development support |
| Reward | Shared Pure | Shared Pure on complete applied control |
| Initialization | Fresh PPO | Fresh PPO selector; frozen expert pair |
| Physical target | 5,000,000 | 5,000,000 |
| Parallel environments | 4 | 4 |
| Policy/value hidden layers | 256, 256 | 256, 256 |
| Rollout length per environment | 2,048 physical steps | 512 high-level decisions |
| Batch size | 512 | 512 |
| PPO epochs | 10 | 10 |
| Learning rate | 0.0003 | 0.0003 |
| Discount | 0.999 per physical step | 0.999 per high-level decision at period 5 |
| GAE lambda | 0.95 | 0.95 |
| Entropy coefficient | 0.004 | 0.01 |
| PPO clip range | 0.2 | 0.2 |
| Observation/reward normalization | Independent VecNormalize per run | Independent gate VecNormalize; expert normalizers frozen |
| Checkpoint target interval | 500,000 physical steps | 500,000 physical steps |
| Development episodes | 20 | 20 |
| Selection | Fixed final budget | Fixed final budget |

Configured low-level scenario, reset, noise, and model seeds are paired between Pure and residual within each domain/seed. The dynamics use the same original opponent behavior; action parameterization is the intended difference. Each scenario reset advances its own RNG stream. PPO construction can reset a vector environment's pending seeds, so the recorded physical reset stream is set explicitly after constructing PPO.

PPO finishes a complete rollout and update before stopping. A target of B physical steps can therefore end above B. The actual count and permitted bound are checked, and complete episode steps plus unfinished tails must equal the total. Development steps are recorded separately and excluded from the training budget.

For the high-level selector, one decision spans up to H=5 physical steps. The chosen expert is held for that window, but its neural action and the residual PN composition are recomputed at every physical step. The default high-level features add six entries to the physical observation, producing 34 dimensions in 3D and 44 in Aero. The categorical action space is Discrete(2): 0 selects Pure, 1 selects PN residual.

Test-set casebanks are bundled for separate evaluation interfaces; these training runners exclude them from optimization and checkpoint selection. Source case banks retain their archived filenames and 1,000 cases per support. This does not demonstrate test-independent selection of historical baseline weights.
