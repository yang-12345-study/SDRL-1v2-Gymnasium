# Runtime, outputs, and reproducibility

Recommended environment: Python 3.11, NumPy 1.26.0, Gymnasium 1.2.3, Stable-Baselines3 2.8.0, and a compatible PyTorch build. The trainers set one Torch thread and use CPU computation; vectorized environments use spawn to support Windows and Linux. Run commands from the repository root so relative output/configuration paths have an explicit base.

Each run creates a new directory. It saves the input configuration and source hashes, periodic/final model files, paired VecNormalize files, RNG/worker states, training episode records, unfinished tails, optimizer metrics, and development scores. The high-level run also records expert file hashes, tensor digests, normalizer digests, physical usage counts, switches, and checkpoint bindings.

SB3 model files include the optimizer. Saved RNG/worker snapshots support inspection and recovery development, but this release does not implement or claim an audited, bitwise-exact resume from an arbitrary interrupted rollout. Preserve a failed directory and start a distinct output directory for a technical retry.

Low-level and SDRL normalizers are separate. Expert normalizers are loaded with training=False and norm_reward=False for inference. Hashes and statistics are checked before and after SDRL learning. Registration verifies that the selected expert runs report the shared Pure reward and that their final model/normalizer hashes match the completed run state.

The SDRL runtime preserves the original gate's episode boundary convention: a physical termination or timeout ends the high-level transition as terminated=True, truncated=False. This matches its archived PPO bootstrap semantics; low-level environments retain their original terminated/truncated distinction.

Historical full-state initial SHA values depend on system math libraries as well as package versions. The fixed-case testing factories enforce Hard SHA by default; strict_initial=False is an explicitly marked interface demonstration setting and records actual/expected SHA status. Historical bitwise compatibility is distinct from source integrity, reward equality, and same-runtime trajectory checks.

This repository initially publishes training code, configuration, and environments. The short release-check weights are integration artifacts and are not included as pretrained paper models. Existing full archives are available in the project's Hugging Face dataset: https://huggingface.co/datasets/shuod132/1v2. Historical checkpoint identity must remain attached to historical results.
