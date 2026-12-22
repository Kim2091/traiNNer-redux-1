from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from torch import Tensor, nn
from traiNNer.archs.gwin_arch import GWIN
from traiNNer.archs.tfdatv3_arch import tfdatv3

SMALL: dict[str, Any] = {
    "embed_dim": 32,
    "num_groups": 1,
    "depth_per_group": 2,
    "mid_dim": 16,
    "detail_ch": 8,
}


def make(scale: int, **options: Any) -> GWIN:
    """A small network whose last layer is open: a new one returns its input."""
    torch.manual_seed(0)
    net = GWIN(scale=scale, **(SMALL | options)).eval()
    last = net.full_size.to_picture[-1]
    assert isinstance(last, nn.Conv2d)
    nn.init.normal_(last.weight, std=0.01)
    return net


def enlarged(x: Tensor, scale: int) -> Tensor:
    if scale == 1:
        return x
    return nn.functional.interpolate(x, scale_factor=float(scale), mode="bilinear")


@pytest.mark.parametrize("scale", [1, 2, 3, 4, 8])
def test_starts_as_no_change(scale: int) -> None:
    x = torch.rand(1, 3, 32, 32)
    with torch.inference_mode():
        out = GWIN(scale=scale, **SMALL).eval()(x)
    torch.testing.assert_close(out, enlarged(x, scale))


@pytest.mark.parametrize("scale", [1, 2, 3, 4])
def test_any_size_and_padding_only_at_the_border(scale: int) -> None:
    net = make(scale)
    h, w = 2 * net.align, 3 * net.align
    x = torch.rand(1, 3, h, w)
    with torch.inference_mode():
        whole = net(x)
        cut = net(x[..., : h - 3, : w - 5])
        padded = nn.functional.pad(
            x[..., : h - 3, : w - 5], (0, 5, 0, 3), mode="replicate"
        )
        same = net(padded)[..., : (h - 3) * scale, : (w - 5) * scale]
    assert whole.shape == (1, 3, h * scale, w * scale)
    assert cut.shape == (1, 3, (h - 3) * scale, (w - 5) * scale)
    torch.testing.assert_close(cut, same)


@pytest.mark.parametrize("scale", [1, 2, 3])
def test_every_part_learns(scale: int) -> None:
    net = make(scale).train()
    net(torch.rand(1, 3, 32, 32)).square().mean().backward()
    for name, weight in net.named_parameters():
        assert weight.grad is not None and weight.grad.abs().max() > 0, name


@pytest.mark.parametrize("scale", [1, 2])
def test_tfdatv3_starts_from_a_gwin_checkpoint(scale: int) -> None:
    """The video network then restores a single frame exactly as GWIN does."""
    net = make(scale)
    video = tfdatv3(scale=scale, clip_size=1, num_heads=4, **SMALL).eval()
    missing, unexpected = video.load_state_dict(net.state_dict(), strict=False)
    assert not unexpected
    parts = ("conv_first.", "cell.", "fuse.", "flow_net.", "full_size.near.")
    assert all(name.startswith(parts) for name in missing)
    nn.init.zeros_(video.conv_first[-1].weight)  # type: ignore[arg-type]
    x = torch.rand(1, 3, 32, 64)
    with torch.inference_mode():
        torch.testing.assert_close(video(x[:, None]), net(x))


@pytest.mark.parametrize("scale", [1, 2, 4])
def test_onnx_at_any_size(scale: int, tmp_path: Path) -> None:
    ort = pytest.importorskip("onnxruntime")
    net = make(scale).requires_grad_(False)
    path = str(tmp_path / "gwin.onnx")
    torch.onnx.export(
        net,
        (torch.rand(1, 3, 32, 64),),
        path,
        dynamo=False,
        opset_version=19,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "n", 2: "h", 3: "w"}, "output": {0: "n"}},
    )
    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    for shape in ((1, 3, 32, 64), (2, 3, 45, 39)):
        x = torch.rand(shape)
        got = session.run(None, {"input": x.numpy()})[0]
        np.testing.assert_allclose(got, net(x).numpy(), atol=2e-5)


def test_wrong_options() -> None:
    wrong: tuple[dict[str, Any], ...] = (
        {"scale": 5},
        {"num_heads": 7},
        {"local_kernel": 4},
    )
    for options in wrong:
        with pytest.raises(ValueError):
            GWIN(**(SMALL | options))
