"""Public configurations must work independently of the original workstation."""

from pathlib import Path
import tomllib

from hydra import compose, initialize_config_dir
from omegaconf.errors import InterpolationResolutionError
import pytest
from setuptools import find_namespace_packages


ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "egomimic" / "hydra_configs"
VARIANTS = (
    ("memoryhpt_history8", "MEMORYHPT_DATA_ROOT"),
    ("memoryhpt_target", "MEMORYHPT_TARGET_DATA_ROOT"),
    ("memoryhpt_cached", "MEMORYHPT_FEATURE_DATA_ROOT"),
)


@pytest.mark.parametrize("config_name,data_variable", VARIANTS)
def test_public_config_uses_explicit_paths_and_matching_schema(
    monkeypatch, tmp_path, config_name, data_variable
):
    dataset = tmp_path / "dataset with spaces"
    monkeypatch.setenv(data_variable, str(dataset))
    monkeypatch.setenv("MEMORYHPT_INIT_CHECKPOINT", str(tmp_path / "base.ckpt"))
    monkeypatch.setenv("MEMORYHPT_NORM_STATS", str(tmp_path / "norm-stats"))
    # A caller need not launch from the author's repository location.
    monkeypatch.chdir(tmp_path)
    with initialize_config_dir(config_dir=str(CONFIGS), version_base="1.3"):
        cfg = compose(config_name=config_name, overrides=["trainer.max_steps=123"])
    assert cfg.data.train_datasets.so100_singlearm.resolver.folder_path == str(dataset)
    assert cfg.model.scheduler.T_max == 123
    assert cfg.model.robomimic_model.trunk.observation_horizon == 8
    assert cfg.model.robomimic_model.ac_keys.so100_singlearm == "actions_joint_query_delta"
    assert cfg.model.robomimic_model.data_schematic is None
    if config_name != "memoryhpt_history8":
        assert cfg.data.valid_datasets.so100_singlearm.resolver.folder_path == str(dataset)
        assert cfg.init_from_checkpoint == str(tmp_path / "base.ckpt")
        assert cfg.norm_stats.precomputed_norm_path == str(tmp_path / "norm-stats")


@pytest.mark.parametrize("config_name,data_variable", VARIANTS)
def test_missing_data_path_does_not_fall_back_to_another_dataset(
    monkeypatch, config_name, data_variable
):
    monkeypatch.delenv(data_variable, raising=False)
    with initialize_config_dir(config_dir=str(CONFIGS), version_base="1.3"):
        cfg = compose(config_name=config_name)
    with pytest.raises(InterpolationResolutionError, match=data_variable):
        _ = cfg.data.train_datasets.so100_singlearm.resolver.folder_path


def test_package_discovery_does_not_include_vendored_or_local_trees():
    config = tomllib.loads((ROOT / "pyproject.toml").read_text())
    discovery = config["tool"]["setuptools"]["packages"]["find"]
    packages = find_namespace_packages(
        where=str(ROOT), include=discovery["include"], exclude=discovery["exclude"]
    )
    assert "egomimic.models" in packages
    assert all(name == "egomimic" or name.startswith("egomimic.") for name in packages)
    assert not any(name.startswith(("egomimic.robot.eva.eva_ws", "egomimic.robot.eva.stanford_repo", "egomimic.robot.oculus_reader")) for name in packages)
