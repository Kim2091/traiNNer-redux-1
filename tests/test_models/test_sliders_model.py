"""Training a generator with sliders and with the loss against its own grid."""

import sys
from os import path as osp
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml
from pytest import MonkeyPatch
from traiNNer.models.sr_model import SRModel
from traiNNer.utils.config import Config

ROOT = osp.abspath(osp.join(__file__, osp.pardir, osp.pardir, osp.pardir))


def make_model(
    tmp_path: Path, monkeypatch: MonkeyPatch, train: dict[str, Any], **network: Any
) -> SRModel:
    template = "options/_templates/train/TRGWIN/TRGWIN_gan.yml"
    with open(osp.join(ROOT, template)) as f:
        cfg = yaml.safe_load(f)
    cfg["scale"] = 2
    cfg["datasets"].pop("val", None)
    cfg["val"]["val_enabled"] = False
    cfg["use_amp"] = False
    cfg["network_g"] = {
        "type": "trgwin",
        "embed_dim": 32,
        "num_groups": 1,
        "depth_per_group": 1,
        "mid_dim": 16,
        "train_flow": False,
        **network,
    }
    cfg["train"]["losses"] = [
        {"type": "charbonnierloss", "loss_weight": 1.0},
        {"type": "ganloss", "gan_type": "vanilla", "loss_weight": 0.1},
    ]
    cfg["train"].update(train)
    path = tmp_path / "sliders.yml"
    path.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(sys, "argv", ["", "-opt", str(path)])
    monkeypatch.setattr(Config, "_config", None)
    monkeypatch.setattr(Config, "_args", None)
    opt, _ = Config.load_config_from_file(ROOT, is_train=True)
    opt.num_gpu = 0
    opt.path.pretrain_network_g = None
    opt.path.pretrain_network_d = None
    torch.manual_seed(0)
    return SRModel(opt)


@pytest.mark.parametrize("reuse", [False, True])
def test_step_with_sliders_and_grid_loss(
    tmp_path: Path, monkeypatch: MonkeyPatch, reuse: bool
) -> None:
    train = {"grid_loss_weight": 1.0, "reuse_d_fake_forward": reuse}
    model = make_model(tmp_path, monkeypatch, train, sliders=True)
    assert model.train_sliders and model._detail_labels == {"l_g_gan"}  # noqa: SLF001
    before = {k: v.clone() for k, v in model.net_g.state_dict().items()}
    gt = torch.rand(2, 3, 64, 64)
    for step in range(1, 4):
        model.feed_data({"lq": torch.rand(2, 5, 3, 32, 32), "gt": gt})
        model.optimize_parameters(step, 0, True)
        assert model.gt is not None
        torch.testing.assert_close(model.gt, gt)  # the changed HR stays in the step
    log = model.get_current_log()
    assert log["l_g_grid"] > 0
    after = model.net_g.state_dict()
    moved = [k for k in before if not torch.equal(before[k], after[k])]
    assert "sliders.to_scales.weight" in moved and "sliders.embed.0.weight" in moved


@pytest.mark.parametrize("value", [0.0, 0.5])
def test_detail_scales_the_gan_loss(
    tmp_path: Path, monkeypatch: MonkeyPatch, value: float
) -> None:
    model = make_model(tmp_path, monkeypatch, {}, sliders=True)
    x, gt = torch.rand(2, 5, 3, 32, 32), torch.rand(2, 3, 64, 64)
    state = {k: v.clone() for k, v in model.net_g.state_dict().items()}
    losses = []
    for detail in (1.0, value):
        model.net_g.load_state_dict(state)
        values = torch.tensor([[1.0, 1.0, detail]] * 2)
        inputs = {"lq": x, "gt": gt, "sliders": values}
        loss, _, _ = model._train_step(inputs, False)  # noqa: SLF001
        losses.append(float(loss["l_g_gan"]))
    assert losses[0] > 0
    assert losses[1] == pytest.approx(value * losses[0], rel=2e-2)


def test_sliders_refuse_mixed_images(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="use_moa"):
        make_model(tmp_path, monkeypatch, {"use_moa": True}, sliders=True)


def test_plain_network_trains_as_before(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    model = make_model(tmp_path, monkeypatch, {})
    assert not model.train_sliders
    model.feed_data({"lq": torch.rand(2, 5, 3, 32, 32), "gt": torch.rand(2, 3, 64, 64)})
    model.optimize_parameters(1, 0, True)
    assert "l_g_grid" not in model.get_current_log()
