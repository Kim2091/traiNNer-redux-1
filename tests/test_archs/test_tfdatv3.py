"""TFDATv3: the properties its design rests on, and its ONNX graphs."""

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor
from traiNNer.archs.tfdatv2_arch import tfdatv2
from traiNNer.archs.tfdatv3_arch import (
    Flow,
    LRFlow,
    RecurrentState,
    TFDATv3,
    _split,
    tfdatv3,
    warp,
)

SMALL: dict[str, Any] = {
    "embed_dim": 32,
    "num_groups": 1,
    "depth_per_group": 1,
    "drop_path_rate": 0.0,
    "mid_dim": 16,
}


def make(seed: int = 0, **kwargs: Any) -> TFDATv3:
    """A small network whose temporal path is open, as after training."""
    torch.manual_seed(seed)
    options: dict[str, Any] = {"scale": 1, "clip_size": 5, **SMALL, **kwargs}
    net = tfdatv3(**options).eval()
    with torch.no_grad():
        for m in (net.fuse.proj, net.fuse.cue_bias, net.cell.fuse.cue_bias):
            m.weight.normal_(std=0.3)
        for level in net.flow_net.levels:
            level.head.weight.normal_(std=0.05)  # type: ignore[union-attr]
        net.flow_net.up_mask.weight.normal_(std=0.1)
        net.flow_net.reliability.weight.normal_(std=0.1)
    return net


def clip(t: int, h: int = 64, w: int = 96, b: int = 1, seed: int = 1) -> Tensor:
    """A smooth pattern panning by (2.5, 1) px per frame."""
    g = torch.Generator().manual_seed(seed)
    big = torch.rand((b, 3, (h + 80) // 4, (w + 80) // 4), generator=g)
    big = F.interpolate(big, scale_factor=4.0, mode="bicubic").clamp(0, 1)
    frames = []
    for i in range(t):
        shift = torch.zeros((b, 2, *big.shape[-2:]))
        shift[:, 0], shift[:, 1] = 2.5 * i, 1.0 * i
        frames.append(warp(big, _split(torch.zeros_like(shift), shift))[..., :h, :w])
    return torch.stack(frames, dim=1)


@pytest.mark.parametrize("magnitude", [0.4, 7.0, 40.0])
def test_warp_matches_grid_sample(magnitude: float) -> None:
    torch.manual_seed(0)
    x = torch.rand(2, 3, 24, 40, dtype=torch.float64)
    flow = (torch.rand(2, 2, 24, 40, dtype=torch.float64) - 0.5) * 2 * magnitude
    yy, xx = torch.meshgrid(torch.arange(24), torch.arange(40), indexing="ij")
    grid = torch.stack(
        [(xx + flow[:, 0]) / 39 * 2 - 1, (yy + flow[:, 1]) / 23 * 2 - 1], -1
    )
    expected = F.grid_sample(x, grid, padding_mode="border", align_corners=True)
    split = _split(torch.zeros_like(flow), flow)
    assert split.res.abs().max() <= 0.5
    torch.testing.assert_close(warp(x, split), expected)


def test_split_flow_keeps_sub_pixel_motion_in_bf16() -> None:
    x = clip(1, 64, 256)[:, 0]
    flow = torch.zeros(1, 2, 64, 256)
    flow[:, 0], flow[:, 1] = -100.3, 5.2
    split = _split(torch.zeros_like(flow), flow)
    exact = warp(x, split)
    low = Flow(split.base.bfloat16(), split.res.bfloat16())
    plain = Flow(torch.zeros_like(flow).bfloat16(), flow.bfloat16())
    split_error = (warp(x, low) - exact).abs().mean()
    plain_error = (warp(x, plain) - exact).abs().mean()
    assert split_error < 1e-3
    assert plain_error > 5 * split_error


@pytest.mark.parametrize("scale", [1, 2, 3, 4])
def test_starts_as_the_single_frame_network(scale: int) -> None:
    torch.manual_seed(0)
    net = tfdatv3(scale=scale, clip_size=5, **SMALL).eval()
    x = clip(5, 40, 56)
    other = torch.rand_like(x)
    other[:, 2] = x[:, 2]
    with torch.no_grad():
        out = net(x)
        assert out.shape == (1, 3, 40 * scale, 56 * scale)
        torch.testing.assert_close(out, net(other))
        torch.testing.assert_close(out, net(x[:, 2:3]))
        torch.testing.assert_close(out, net(x.flatten(1, 2)))  # vs-mlrt's layout


def assert_same(actual: Tensor, expected: Tensor) -> None:
    """Equal up to rounding from different batch layouts."""
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=1e-4)


def test_neighbours_matter_once_trained() -> None:
    net, x = make(), clip(5)
    other = x.clone()
    other[:, 0] = 1 - other[:, 0]  # the farthest frame reaches the output
    with torch.no_grad():
        assert (net(x) - net(other)).abs().max() > 1e-5


def test_time_reversal_changes_nothing() -> None:
    net, x = make(), clip(7)
    with torch.no_grad():
        assert_same(net(x), net(x.flip(1)))


def test_stream_equals_whole_sequence() -> None:
    """Calls of any length give the same frames, given the same look-ahead, and the
    carried state doesn't depend on the look-ahead at all."""
    net, x = make(output="sequence", lookahead=1), clip(8)
    with torch.no_grad():
        whole, end = net.forward_sequence(x, n_out=7)
        state: RecurrentState | None = None
        steps = []
        for t in range(7):
            y, state = net.forward_sequence(x[:, t : t + 2], state, n_out=1)
            steps.append(y)
        assert state is not None
        assert_same(state.h, end.h)
        # frame 6 reads one frame ahead either way
        assert_same(steps[6][:, 0], whole[:, 6])

        # the exported call, two frames at a time
        h = torch.zeros_like(end.h)
        previous, chunks = torch.rand_like(x[:, :1]), []
        for t in (0, 2, 4):
            frames = torch.cat([previous, x[:, t : t + 3]], dim=1)
            y, h = net.forward_stream(frames, h, lookahead=1)
            previous = x[:, t + 1 : t + 2]
            chunks.append(y)
        for t in (1, 3, 5):  # these read exactly one frame ahead, as the steps did
            got = chunks[t // 2][:, 1]
            assert_same(got, steps[t][:, 0])


def test_reset_is_a_new_stream() -> None:
    net, x = make(output="sequence", lookahead=0), clip(6, b=2)
    reset = torch.zeros(2, 6, dtype=torch.bool)
    reset[0, 3] = True
    with torch.no_grad():
        joined, end = net.forward_sequence(x, reset_mask=reset)
        head, _ = net.forward_sequence(x[:1, :3])
        tail, tail_end = net.forward_sequence(x[:1, 3:])
        plain, _ = net.forward_sequence(x[1:])
    assert_same(joined[:1], torch.cat([head, tail], dim=1))
    assert_same(end.h[:1], tail_end.h)
    assert_same(joined[1:], plain)


def test_state_stays_bounded_over_a_long_stream() -> None:
    net = make(output="sequence", lookahead=0)
    x = clip(2, 32, 32)
    peaks = []
    with torch.no_grad():
        state: RecurrentState | None = None
        for t in range(200):
            _, state = net.forward_sequence(x[:, t % 2][:, None], state, n_out=1)
            peaks.append(state.h[:, :-1].abs().max().item())
    assert max(peaks[100:]) < 1.5 * max(peaks[:20])


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_whole_network_in_half_precision(dtype: torch.dtype) -> None:
    """Every weight and activation cast, as an exported graph's converter does."""
    net, x = make(), clip(5)
    with torch.no_grad():
        full = net(x)
        half = make().to(dtype)(x.to(dtype)).float()
    assert half.isfinite().all()
    assert (half - full).abs().mean() < 0.01


def test_matching_finds_a_shift() -> None:
    """The match itself is computed, not learned: given features that agree, one
    level finds the offset, also when it starts from a wrong flow."""
    torch.manual_seed(0)
    level = LRFlow().levels[1]
    with torch.no_grad():
        level.head.bias[0] = 20.0  # type: ignore[index,union-attr]  # trust the match
    big = F.normalize(torch.randn(1, 48, 40, 40), dim=1)
    target, source = big[..., 8:32, 8:32], big[..., 7:31, 10:34]  # motion (-2, +1)
    start = Flow(torch.ones(1, 2, 24, 24), torch.zeros(1, 2, 24, 24))
    context, coarse = torch.zeros(1, 72, 24, 24), torch.zeros(1, 96, 24, 24)
    with torch.no_grad():
        flow = level(source, target, context, start, coarse)[0].total()
    inner = flow[:, :, 4:-4, 4:-4]
    assert (inner[:, 0] + 2).abs().max() < 0.3
    assert (inner[:, 1] - 1).abs().max() < 0.3


def test_training_losses_and_gradients() -> None:
    net = make(output="sequence", lookahead=1).train()
    x = clip(5, 32, 48, b=2)
    cam = torch.zeros(2, 5, 4)
    cam[0, 1:] = torch.tensor([1.0, 1.0, -2.5, -1.0])
    out, state = net(
        x, return_state=True, use_checkpoint=True, cam_flow=cam, n_out=4,
        reset_mask=torch.zeros(2, 5, dtype=torch.bool),
    )  # fmt: skip
    assert out.shape == (2, 4, 3, 32, 48)
    assert state.h.shape == (2, net.state_ch + 1, 32, 64)
    aux = net.get_aux_losses(0)
    assert set(aux) == {"l_g_flow_aux", "l_g_flow_sup"}
    (out.mean() + sum(aux.values())).backward()  # type: ignore[union-attr]
    for module in (net.flow_net, net.cell.fuse, net.cell.to_state, net.fuse):
        for name, p in module.named_parameters():
            assert p.grad is not None and p.grad.isfinite().all(), name
    assert "l_g_flow_aux" not in net.get_aux_losses(net.flow_aux_anneal_iters)


def test_frozen_flow() -> None:
    net = make(train_flow=False).train()
    net(clip(5, 32, 32)).mean().backward()
    assert net.get_aux_losses(0) == {}
    assert all(p.grad is None for p in net.flow_net.parameters())


def test_loads_the_shared_part_of_tfdatv2() -> None:
    v2 = tfdatv2(scale=1, clip_size=5, **SMALL)
    net = tfdatv3(scale=1, clip_size=5, **SMALL)
    mapped = net.map_state_dict(v2.state_dict())
    result = net.load_state_dict(mapped, strict=False)
    assert not result.unexpected_keys
    new_parts = ("cell.", "fuse.", "flow_net.")
    assert all(k.startswith(new_parts) for k in result.missing_keys)
    name = "groups.0.conv.weight"
    torch.testing.assert_close(net.state_dict()[name], v2.state_dict()[name])


# Ops with a DirectML kernel in ONNX Runtime, plus the shape and index ops it runs
# on the CPU next to them.
# The ops of a default-size network that ran with DirectML (ONNX Runtime 1.24.4). At a
# dynamic size ONNX Runtime keeps the size arithmetic among them on the CPU. "Gelu" is
# left out: in an fp32 graph of opset 20 it falls back to the CPU, once per block.
DIRECTML_OPS = {
    "Add", "Cast", "Clip", "Concat", "Constant", "ConstantOfShape", "Conv",
    "DepthToSpace", "Div", "Equal", "Erf", "Exp", "Expand", "Floor", "Gather",
    "GlobalAveragePool", "Greater", "Identity", "LayerNormalization", "LeakyRelu",
    "Less", "MatMul", "Max", "Min", "Mul", "Or", "Pad", "Pow", "Range", "ReduceL2",
    "ReduceMax", "ReduceSum", "Reshape", "Resize", "Shape", "Sigmoid", "Slice",
    "Softmax", "Split", "Sqrt", "Squeeze", "Sub", "Tanh", "Transpose", "Unsqueeze",
    "Where",
}  # fmt: skip


@pytest.mark.parametrize("scale", [1, 2])
def test_window_onnx(tmp_path: Path, scale: int) -> None:
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    net = make(scale=scale)
    path = str(tmp_path / "window.onnx")
    axes = {2: "height", 3: "width"}
    torch.onnx.export(
        net, (clip(5).flatten(1, 2),), path, dynamo=False, opset_version=17,
        input_names=["input"], output_names=["output"],
        dynamic_axes={"input": axes, "output": axes},
    )  # fmt: skip
    model = onnx.load(path)
    assert {n.op_type for n in model.graph.node} <= DIRECTML_OPS
    channels = model.graph.output[0].type.tensor_type.shape.dim[1]
    assert channels.dim_value == 3  # Vapourkit refuses an unresolved channel count
    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    for h, w in ((64, 96), (96, 160)):
        x = clip(5, h, w).flatten(1, 2)
        got = session.run(None, {"input": x.numpy()})[0]
        with torch.no_grad():
            np.testing.assert_allclose(got, net(x).numpy(), atol=2e-4)


def load_exporter() -> Any:
    path = Path(__file__).resolve().parents[2] / "scripts/onnx/export_tfdatv3_stream.py"
    spec = importlib.util.spec_from_file_location("export_tfdatv3_stream", path)
    assert spec is not None and spec.loader is not None
    export = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(export)
    return export


def test_fixed_size_onnx_slices_no_single_pixel(tmp_path: Path) -> None:
    """DirectML can't compile a graph that cuts a 1x1 picture out of a larger one
    ("The parameter is incorrect"), though ONNX Runtime's CPU runs it."""
    onnx = pytest.importorskip("onnx")
    file = tmp_path / "stream.onnx"
    load_exporter().export_stream(make(scale=2), file, size=(64, 96))
    model = onnx.shape_inference.infer_shapes(onnx.load(str(file)), data_prop=True)
    shapes = {
        v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
        for v in model.graph.value_info
    }
    slices = [n for n in model.graph.node if n.op_type == "Slice"]
    assert any(len(shapes.get(n.output[0], [])) == 4 for n in slices)
    for node in slices:
        shape = shapes.get(node.output[0], [])
        assert len(shape) != 4 or shape[2:] != [1, 1], node.name


def test_stream_onnx(tmp_path: Path) -> None:
    """Two calls of the exported step match the network, the second one fed with the
    first one's state."""
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    export = load_exporter()
    net = make(scale=2)
    file = tmp_path / "stream.onnx"
    export.export_stream(net, file, frames=2, lookahead=1)
    assert {n.op_type for n in onnx.load(str(file)).graph.node} <= DIRECTML_OPS
    session = ort.InferenceSession(str(file), providers=["CPUExecutionProvider"])
    x = clip(5, 48, 80)
    got = np.zeros((1, net.state_ch + 1, 48, 80), np.float32)
    want = torch.zeros(got.shape)
    for frames in (torch.cat([x[:, :1], x[:, :3]], dim=1), x[:, 1:5]):
        inputs = {"frames": frames.flatten(1, 2).numpy(), "state": got}
        out, got = session.run(None, inputs)
        with torch.no_grad():
            expected, want = net.forward_stream(frames, want, lookahead=1)
        assert out.shape == (1, 6, 96, 160)
        np.testing.assert_allclose(out, expected.flatten(1, 2).numpy(), atol=5e-4)
        np.testing.assert_allclose(got, want.numpy(), atol=2e-3)
