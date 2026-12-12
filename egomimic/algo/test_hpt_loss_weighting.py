import types

import torch

from egomimic.algo.hpt import HPT
from egomimic.rldb.embodiment.embodiment import get_embodiment_id


class _MutatingPolicy:
    def compute_loss(self, batch):
        image = batch["data"]["image"]
        assert image.ndim == 6
        # Mirror HPTModel.stem_process, which replaces raw camera inputs with
        # encoded features inside the supplied data mapping.
        batch["data"]["image"] = image.mean(dim=3)
        return image.sum() * 0.0


def test_compute_losses_respects_domain_loss_weights():
    hpt = object.__new__(HPT)
    hpt.device = torch.device("cpu")
    hpt.ot = False
    hpt.domains = ["so100_singlearm", "ego_view_right_arm"]
    hpt.domain_loss_weights = {
        "so100_singlearm": 1.0,
        "ego_view_right_arm": 0.2,
    }

    predictions = {
        "so100_singlearm_loss": torch.tensor(2.0),
        "ego_view_right_arm_loss": torch.tensor(4.0),
    }
    batch = {
        get_embodiment_id("so100_singlearm"): {},
        get_embodiment_id("ego_view_right_arm"): {},
    }

    loss_dict = HPT.compute_losses(hpt, predictions, batch)

    torch.testing.assert_close(loss_dict["so100_singlearm_loss"], torch.tensor(2.0))
    torch.testing.assert_close(loss_dict["ego_view_right_arm_loss"], torch.tensor(4.0))
    torch.testing.assert_close(
        loss_dict["action_loss"],
        torch.tensor((1.0 * 2.0 + 0.2 * 4.0) / 1.2),
    )


def test_compute_losses_defaults_missing_domain_weight_to_one():
    hpt = object.__new__(HPT)
    hpt.device = torch.device("cpu")
    hpt.ot = False
    hpt.domains = ["so100_singlearm", "ego_view_right_arm"]
    hpt.domain_loss_weights = {"so100_singlearm": 0.5}

    predictions = {
        "so100_singlearm_loss": torch.tensor(2.0),
        "ego_view_right_arm_loss": torch.tensor(4.0),
    }
    batch = {
        get_embodiment_id("so100_singlearm"): {},
        get_embodiment_id("ego_view_right_arm"): {},
    }

    loss_dict = HPT.compute_losses(hpt, predictions, batch)

    torch.testing.assert_close(
        loss_dict["action_loss"],
        torch.tensor((0.5 * 2.0 + 1.0 * 4.0) / 1.5),
    )


def test_forward_training_preserves_raw_observation_for_ranking_branch():
    hpt = object.__new__(HPT)
    embodiment_id = get_embodiment_id("so100_singlearm")
    hpt.training_step = 0
    hpt.camera_keys = {embodiment_id: ["image"]}
    hpt.proprio_keys = {embodiment_id: []}
    hpt.lang_keys = {embodiment_id: []}
    hpt.history_action_keys = {embodiment_id: []}
    hpt.ac_keys = {embodiment_id: "action"}
    hpt.auxiliary_ac_keys = {}
    hpt.counterfactual_ranking_weight = 0.1
    hpt.freeze_repr = False
    hpt.ot = False
    hpt.nets = {"policy": _MutatingPolicy()}

    def make_hpt_data(self, raw, *_args):
        return {"image": raw["image"], "action": raw["action"]}

    def ranking_loss(self, ranking_batch, _raw, *, embodiment_name):
        assert embodiment_name == "so100_singlearm"
        # Regression check: this must still be [B,T,N,C,H,W] even though the
        # preceding BC forward rewrote its own mapping to encoded rank-5 data.
        assert ranking_batch["data"]["image"].ndim == 6
        return {"ranking_loss": ranking_batch["data"]["action"].sum() * 0.0}

    hpt._robomimic_to_hpt_data = types.MethodType(make_hpt_data, hpt)
    hpt._counterfactual_ranking_loss = types.MethodType(ranking_loss, hpt)

    raw = {
        "image": torch.randn(2, 8, 1, 3, 4, 4),
        "action": torch.randn(2, 3, 2),
    }
    predictions = HPT.forward_training(hpt, {embodiment_id: raw})
    assert "so100_singlearm_counterfactual_ranking_loss" in predictions
