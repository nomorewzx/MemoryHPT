# Deployment templates

The core training and inference entry points are documented in the [project README](../README.md). This directory contains infrastructure-specific scripts used in experiments:

- `vast/`: Supervisor launchers, OSS transfer, dataset preparation and experiment handoff.
- `rock5b/`: RKNN-based rollout on Rock5B hardware.

These are deployment templates, not universal installation commands. In particular, `/workspace/...`, `/venv/main/...`, OSS bucket locations and Supervisor program names refer to the original container layout. Adapt them to your environment and explicitly configure credentials outside the repository.

Some experiment scripts stop jobs or destroy rented instances after completion. Inspect the selected script and its arguments before using it. None of these infrastructure actions is required for local Zarr training.
