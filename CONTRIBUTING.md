# Contributing

MemoryHPT keeps one executable source tree under `egomimic/`. Retain existing public module paths when changing code: Hydra configurations and saved checkpoints refer to these paths.

## Development setup

```bash
source emimic/bin/activate
python -m pip install -e '.[dev]'
python -m pytest tests -q
```

The lightweight tests check public config behavior, path portability and packaging conventions. Focused model and data tests live beside their implementations, for example:

```bash
python -m pytest egomimic/models/test_temporal_memory.py \
  egomimic/inference/test_inference.py \
  egomimic/rldb/zarr/test_target_condition.py \
  egomimic/robot/test_pingti_hpt_target_conditioned_receding_rollout.py -q
```

Run these in the appropriate project environment. They do not replace training or real-robot evaluation. On a Slurm cluster, obtain a GPU allocation before running training or a training smoke test; use your site's resource policy.

## Code and configuration

- Define dependencies and package metadata in `pyproject.toml`; do not maintain a second dependency list in `setup.py` or `requirements.txt`.
- Put reusable algorithms in `algo/` or `models/`, data transforms in `rldb/`, and rollout integrations in `robot/`.
- Keep the `inference/` API independent of hardware drivers. For a new robot, follow the [custom robot guide](docs/custom_robot_inference.md) and test its observation/action mapping separately from the model.
- Add user-facing training entry configs under `egomimic/hydra_configs/`. Keep machine-specific paths in CLI overrides or environment variables.
- Keep tests beside an existing module, or under `tests/` for public entry-point and packaging checks.
- Do not add copied source trees, model binaries, data, credentials or generated run outputs.
- For optional integrations, import installed packages and report missing dependencies clearly. Do not insert a personal checkout into `sys.path`.

## Documentation and pull requests

Use repository-relative links and runnable commands from the repository root. Use `.env.example` for local path configuration. Distinguish a supported entry point from a historical experiment command.

Describe the behavior changed, relevant checks actually run, and any untested hardware or dataset assumptions. Preserve upstream attribution and license notices.
