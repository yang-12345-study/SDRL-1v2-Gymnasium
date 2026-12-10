# Expert manifests

Use `python -m sdrl_gym.register_experts` to create one manifest for a completed Pure/PN residual pair. See the root README for the exact commands.

Generated manifests refer to the completed model, normalizer, and training-state files. Models remain in their run directories and are checked by SHA256 before and after SDRL learning. Use new filenames for different pairs; do not overwrite a manifest used by a running experiment.

No pretrained pair is silently substituted. The formal SDRL path requires completed shared-reward expert runs. Integration-only models require registration with `--allow-smoke` and are rejected unless SDRL uses `--preflight`.
