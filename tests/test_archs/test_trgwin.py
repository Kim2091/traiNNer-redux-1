"""TRGWIN: the properties its design rests on, and its ONNX graphs."""

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor
from traiNNer.archs import trgwin_arch
from traiNNer.archs.arch_info import REQUIRE_32_HW
from traiNNer.archs.gwin_arch import smooth_blocks
from traiNNer.archs.trgwin_arch import (
    MEMORY_KEEP,
    N_CUES,
    TRGWIN,
    Donor,
    Flow,
    FlowOutput,
    LRFlow,
    PixelMemory,
    RecurrentState,
    _split,
    warp,
    warp_grid_sample,
    warp_sharp,
)

SMALL: dict[str, Any] = {
    "embed_dim": 32,
    "num_groups": 1,
    "depth_per_group": 2,  # one block with plain windows, one with shifted ones
    "drop_path_rate": 0.0,
    "mid_dim": 16,
}


def open_picture(net: TRGWIN) -> None:
    """Training starts from "no change". After this, the trunk reaches the picture."""
    torch.manual_seed(7)
    last = net.full_size.to_picture[-1]
    torch.nn.init.normal_(last.weight, std=0.01)  # type: ignore[arg-type]


def make(seed: int = 0, **kwargs: Any) -> TRGWIN:
    """A small network whose temporal path is open, as after training."""
    torch.manual_seed(seed)
    options: dict[str, Any] = {"scale": 1, "clip_size": 5, **SMALL, **kwargs}
    net = TRGWIN(**options).eval()
    open_picture(net)
    with torch.no_grad():
        for m in (net.fuse.proj, net.fuse.cue_bias, net.cell.fuse.cue_bias):
            m.weight.normal_(std=0.3)
        if net.cell.memory is not None:
            net.cell.memory.gate[-2].weight.normal_(std=0.3)  # type: ignore[union-attr]
        net.full_size.near.weight.normal_(std=0.05)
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


@pytest.mark.parametrize("magnitude", [0.6, 30.0])
def test_sharp_warp_matches_bicubic_grid_sample(magnitude: float) -> None:
    x = torch.rand(2, 5, 40, 56, dtype=torch.float64)
    flow = (torch.rand(2, 2, 40, 56, dtype=torch.float64) - 0.5) * 2 * magnitude
    yy, xx = torch.meshgrid(torch.arange(40), torch.arange(56), indexing="ij")
    px, py = flow[:, 0] + xx, flow[:, 1] + yy
    grid = torch.stack([(2 * px + 1) / 56 - 1, (2 * py + 1) / 40 - 1], dim=-1)
    expected = F.grid_sample(
        x, grid, mode="bicubic", padding_mode="border", align_corners=False
    )
    split = _split(torch.zeros_like(flow), flow)
    torch.testing.assert_close(warp_sharp(x, split), expected)
    torch.testing.assert_close(warp_sharp(x, split, 2), expected)
    fast = warp_grid_sample(x.float(), Flow(*(f.float() for f in split)))
    torch.testing.assert_close(fast, expected.float(), atol=2e-4, rtol=0)


def test_sharp_warp_carries_fine_detail_over_many_steps() -> None:
    # stripes 3 pixels wide, moved half a pixel to and fro: the worst case
    x = torch.sin(torch.arange(96) * 2 * torch.pi / 3).expand(1, 1, 8, 96)
    left = {}
    for fn in (warp, warp_sharp):
        y = x
        for step in range(4):
            shift = torch.full((1, 2, 8, 96), 0.5 if step % 2 else -0.5)
            shift[:, 1] = 0
            y = fn(y, _split(torch.zeros_like(shift), shift))
        inner = slice(24, 72)
        left[fn] = ((y * x)[..., inner].sum() / (x * x)[..., inner].sum()).item()
    assert left[warp] < 0.1
    assert left[warp_sharp] > 3 * left[warp]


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


@pytest.mark.parametrize("scale", [1, 2, 3, 4, 8])
def test_starts_as_the_single_frame_network(scale: int) -> None:
    torch.manual_seed(0)
    net = TRGWIN(scale=scale, clip_size=5, **SMALL).eval()
    x = clip(5, 40, 56)
    with torch.no_grad():  # before any training: the enlarged frame itself
        plain = F.interpolate(x[:, 2], scale_factor=float(scale), mode="bilinear")
        torch.testing.assert_close(net(x), plain)
    open_picture(net)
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


def make_deghost(**kwargs: Any) -> TRGWIN:
    net = make(deghost=True, **kwargs)
    with torch.no_grad():
        for name in ("unmoved_tokens", "unmoved_memory", "ghost_share"):
            if hasattr(net, name):
                getattr(net, name).weight.normal_(std=0.1)
        assert net.full_size.unmoved is not None
        net.full_size.unmoved.weight.normal_(std=0.05)
    return net


@pytest.mark.parametrize("scale", [1, 2, 4])
def test_deghost_starts_as_the_network_without_it(scale: int) -> None:
    plain, x = make(scale=scale), clip(5)
    net = TRGWIN(scale=scale, clip_size=5, deghost=True, **SMALL).eval()
    missing, extra = net.load_state_dict(plain.state_dict(), strict=False)
    assert not extra
    assert all("unmoved" in k or "ghost_share" in k for k in missing)
    with torch.no_grad():
        assert_same(net(x), plain(x))


def test_deghost_can_undo_a_ghost_exactly() -> None:
    """A share of the unmoved frame before is all it takes."""
    net = TRGWIN(scale=1, clip_size=5, deghost=True, **SMALL).eval()
    x = clip(5)
    share = 0.2
    haunted = x.clone()
    haunted[:, 2] = (1 - share) * x[:, 2] + share * x[:, 1]
    with torch.no_grad():
        net.ghost_share.bias[0] = share / (1 - share)  # type: ignore[index]
        assert_same(net(haunted), x[:, 2])


@pytest.mark.parametrize("ahead", [1, 2])
def test_deghost_stream_equals_whole_sequence(ahead: int) -> None:
    net, x = make_deghost(output="sequence", lookahead=ahead), clip(8)
    with torch.no_grad():
        state: RecurrentState | None = None
        steps = []
        for t in range(6):
            y, state = net.forward_sequence(x[:, t : t + 1 + ahead], state, n_out=1)
            steps.append(y)
        assert state is not None
        # what stands in front of a starting stream must not matter
        h, previous = torch.zeros_like(state.h), torch.rand_like(x[:, :1])
        for t in range(6):
            frames = torch.cat([previous, x[:, t : t + 1 + ahead]], dim=1)
            y, h = net.forward_stream(frames, h, lookahead=ahead)
            previous = x[:, t : t + 1]
            assert_same(y, steps[t])


def test_deghost_looks_across_cuts_but_not_ahead_of_them() -> None:
    net, x = make_deghost(output="sequence", lookahead=0), clip(6)
    reset = torch.zeros(1, 6, dtype=torch.bool)
    reset[0, 3] = True
    other = x.clone()
    other[:, 3:] = clip(6, seed=3)[:, 3:]
    with torch.no_grad():
        first = net.forward_sequence(x, reset_mask=reset, n_out=6)[0]
        second = net.forward_sequence(other, reset_mask=reset, n_out=6)[0]
        assert_same(first[:, :3], second[:, :3])
        other = x.clone()
        other[:, 2] = clip(6, seed=3)[:, 2]
        second = net.forward_sequence(other, reset_mask=reset, n_out=6)[0]
        assert (first[:, 3] - second[:, 3]).abs().max() > 1e-4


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
    """Every weight and activation cast, as an exported graph's converter does.

    The accuracy is measured with the motion of the full-precision run: an untrained
    network's matches are close calls, which any rounding decides differently.
    """
    net, x = make(), clip(5)
    half = make().to(dtype)
    found: list[FlowOutput] = []
    estimate = net.flow_net.estimate

    def record(*args: Any, **kwargs: Any) -> FlowOutput:
        found.append(estimate(*args, **kwargs))
        return found[-1]

    def replay(*_: Any, **__: Any) -> FlowOutput:
        flow = Flow(*(f.to(dtype) for f in found[0].flow))
        return FlowOutput(
            flow, found[0].cues.to(dtype), found[0].reliability.to(dtype), []
        )

    with torch.no_grad():
        assert half(x.to(dtype)).isfinite().all()
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(net.flow_net, "estimate", record)
            patch.setattr(half.flow_net, "estimate", replay)
            full, low = net(x), half(x.to(dtype)).float()
    assert len(found) == 1
    assert (low - full).abs().mean() < 0.01 * full.abs().mean()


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


def test_channels_last_training() -> None:
    """The trainer's use_channels_last option changes the layout of every weight."""
    x = torch.rand(1, 5, 3, 64, 64)
    plain = make().train()
    last = make().train().to(memory_format=torch.channels_last)  # type: ignore[call-overload]
    outputs = [net(x) for net in (plain, last)]
    torch.testing.assert_close(outputs[0], outputs[1], atol=1e-5, rtol=1e-4)
    outputs[1].mean().backward()


def test_frozen_flow() -> None:
    net = make(train_flow=False).train()
    net(clip(5, 32, 32)).mean().backward()
    assert net.get_aux_losses(0) == {}
    assert all(p.grad is None for p in net.flow_net.parameters())


def largest_cubic_gain() -> float:
    """How much one cubic lookup can amplify a pattern, over all sub-pixel offsets."""
    a, t = -0.75, torch.linspace(0, 1, 201, dtype=torch.float64)[:, None]
    freq = torch.linspace(0, torch.pi, 401, dtype=torch.float64)[None]
    u = 1 - t
    w0, w3 = a * t * u * u, a * u * t * t
    w1 = ((a + 2) * t - (a + 3)) * t * t + 1
    weights = (w0, w1, 1 - w0 - w1 - w3, w3)
    total = sum(w * torch.exp(1j * freq * (i - 1)) for i, w in enumerate(weights))
    assert isinstance(total, Tensor)
    return total.abs().max().item()


def test_memory_cannot_grow_even_when_the_gate_keeps_everything() -> None:
    assert MEMORY_KEEP * largest_cubic_gain() ** 2 < 0.96
    torch.manual_seed(0)
    memory = PixelMemory(3, 8)
    memory.init_weights()
    last = memory.gate[-2]
    assert isinstance(last, torch.nn.Conv2d) and last.bias is not None
    torch.nn.init.constant_(last.bias, 100.0)
    new = torch.rand(1, 8, 48, 48)
    state, cues, valid = new, torch.zeros(1, N_CUES, 48, 48), torch.ones(1, 1, 1, 1)
    with torch.no_grad():
        for step in range(300):  # half a pixel to and fro amplifies the most
            shift = torch.full((1, 2, 48, 48), 0.5 if step % 2 else -0.5)
            moved = warp_sharp(state, _split(torch.zeros_like(shift), shift))
            state = memory(new, Donor(moved, cues, valid, moved, cues))
    assert state.abs().max() < 2 * new.abs().max()


def test_memory_without_a_state_is_the_current_frame() -> None:
    memory = make().cell.memory
    assert memory is not None
    new, old = torch.rand(2, 8, 16, 16), torch.rand(2, 8, 16, 16)
    cues = torch.zeros(2, N_CUES, 16, 16)
    none = Donor(old, cues, torch.zeros(2, 1, 1, 1), old, cues)
    torch.testing.assert_close(memory(new, none), new, rtol=0, atol=0)
    torch.testing.assert_close(memory(new, None), new, rtol=0, atol=0)


@pytest.mark.parametrize("scale", [1, 2, 4])
def test_details_come_from_memory_and_neighbouring_frames(scale: int) -> None:
    """Each source on its own changes the output, pixel by pixel."""
    net = make(scale=scale)
    torch.manual_seed(1)
    frame, moved = torch.rand(1, 3, 16, 16), torch.rand(1, 3, 16, 16)
    pixels = torch.rand(1, net.state_ch, 16, 16)
    cues = torch.rand(1, N_CUES, 16, 16)
    tokens = torch.rand(1, 32, 16 // net.unshuffle, 16 // net.unshuffle)

    def finish(donors: list[tuple[Donor, Tensor]]) -> Tensor:
        _, kept = net.full_size.encode(frame)
        return net.full_size.restore(tokens, frame, kept, donors)

    def run(pixels: Tensor, moved: Tensor, valid: float = 1.0) -> Tensor:
        donor = Donor(pixels, cues, torch.full((1, 1, 1, 1), valid), pixels, cues)
        return finish([(donor, moved)])

    with torch.no_grad():
        plain = run(pixels, moved)
        for channel in range(net.state_ch):
            other = pixels.clone()
            other[:, channel] += 1
            assert (run(other, moved) - plain).abs().max() > 1e-4
        assert (run(pixels, moved + 1) - plain).abs().max() > 1e-4
        alone = finish([])
        torch.testing.assert_close(run(pixels, moved, 0.0), alone, rtol=0, atol=0)


@pytest.mark.parametrize("scale", [1, 2, 4])
def test_every_part_learns(scale: int) -> None:
    net = make(scale=scale, train_flow=False).train()
    net(clip(5)).square().mean().backward()
    parts = (net.cell, net.fuse, net.groups, net.full_size)
    for part in parts:
        for name, weight in part.named_parameters():
            assert weight.grad is not None and weight.grad.abs().max() > 0, name


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"detail_ch": 0}, "detail_ch"),
        ({"detail_ch": 0, "memory_ch": 0}, "detail_ch"),
        ({"local_kernel": 6}, "odd"),
    ],
)
def test_options_that_do_not_fit(options: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        TRGWIN(scale=1, **SMALL, **options)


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


@pytest.mark.parametrize("scale", [1, 2, 4])
def test_window_onnx(tmp_path: Path, scale: int) -> None:
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    net = make(scale=scale)
    size = net.align  # the smallest: convert_to_onnx.py traces dynamic sizes at 32
    path = str(tmp_path / "window.onnx")
    axes = {0: "batch", 2: "height", 3: "width"}
    torch.onnx.export(
        net, (clip(5, size, size).flatten(1, 2),), path, dynamo=False, opset_version=17,
        input_names=["input"], output_names=["output"],
        dynamic_axes={"input": axes, "output": axes},
    )  # fmt: skip
    model = onnx.load(path)
    assert {n.op_type for n in model.graph.node} <= DIRECTML_OPS
    channels = model.graph.output[0].type.tensor_type.shape.dim[1]
    assert channels.dim_value == 3  # Vapourkit refuses an unresolved channel count
    # A size turned into a float stays FP32 when the graph is converted to FP16, and
    # the conversion then fails.
    assert not [
        n.name for n in model.graph.node
        if n.op_type == "Cast" and n.attribute[0].i == onnx.TensorProto.FLOAT
    ]  # fmt: skip
    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    for b, h, w in ((1, 64, 96), (1, 96, 160), (3, 64, 96)):
        x = clip(5, h, w, b).flatten(1, 2)
        got = session.run(None, {"input": x.numpy()})[0]
        with torch.no_grad():
            np.testing.assert_allclose(got, net(x).numpy(), atol=2e-4)


@pytest.mark.parametrize("ahead", [1, 2])
def test_stream_like_training_matches_a_shorter_window(ahead: int) -> None:
    """Hiding the frames behind the look-ahead equals not having them, and splitting
    off the past without gradients changes nothing but the gradients."""
    net = make(
        clip_size=9, train_flow=False, train_lookahead=[ahead, ahead], grad_frames=2
    ).train()
    x = clip(9, b=2)
    want, _ = net._run(x[:, : 4 + ahead + 1], 4, 1)  # noqa: SLF001
    got = net(x)
    torch.testing.assert_close(got, want, atol=1e-5, rtol=0)
    x.requires_grad_()
    net(x).sum().backward()
    assert x.grad is not None
    used = x.grad.abs().amax((0, 2, 3, 4)) > 0
    # frames 2 and 3 with gradients, and frame 1 as the picture their flow starts from
    assert used.tolist() == [1 <= t <= 4 + ahead for t in range(9)]


def test_encoder_groups_keep_the_weights_and_the_stream() -> None:
    plain = make(num_groups=2)
    net = make(num_groups=2, encoder_groups=1)
    assert net.state_dict().keys() == plain.state_dict().keys()
    x = clip(6)
    whole, _ = net.forward_sequence(x, n_out=4)
    zero = torch.zeros(1, net.state_ch + 1, *x.shape[-2:])
    first, state = net.forward_stream(torch.cat([x[:, :1], x[:, :4]], 1), zero, 2)
    second, _ = net.forward_stream(x[:, 1:6], state, 2)
    torch.testing.assert_close(second, whole[:, 2:4], atol=1e-5, rtol=0)
    assert first.shape == second.shape


def test_upsampled_flow_keeps_a_small_remainder() -> None:
    """At a sharp motion edge too, where a pixel can take its neighbour's flow."""
    net = LRFlow().eval()
    net.up_mask.weight.data.normal_(std=0.1)
    base = torch.zeros(1, 2, 12, 12)
    base[:, 0, :, 6:] = 10
    flow = Flow(base, torch.zeros_like(base))
    up = net._upsample(flow, net.up_mask(torch.randn(1, 48, 12, 12)))  # noqa: SLF001
    assert up.res.abs().max() <= 0.5
    assert up.total()[:, 0].max() > 30


def test_lookups_split_the_frame_pairs_only_for_inference() -> None:
    """All pairs at once would need gigabytes for one tensor at 1080p. Training stays
    batched, also in the part of a clip that gets no gradients."""
    sizes: list[int] = []
    lookup = trgwin_arch._lookup  # noqa: SLF001

    def spy(x: Tensor, ix: Tensor, iy: Tensor) -> Tensor:
        sizes.append(x.shape[0])
        return lookup(x, ix, iy)

    net = make(clip_size=9, train_flow=False, train_lookahead=[1, 1], grad_frames=2)
    x = clip(9, b=2)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(trgwin_arch, "_lookup", spy)
        split = net(x)
        assert set(sizes) == {2}  # one pair of both clips
        patch.setattr(trgwin_arch, "_in_parts", lambda fn, _, *args: fn(*args))
        torch.testing.assert_close(split, net(x), atol=1e-5, rtol=0)
        patch.undo()
        patch.setattr(trgwin_arch, "_lookup", spy)
        sizes.clear()
        net.train()(x)
    # Before the gradients start: 4 matching steps on 1 pair, 1 step along time. After:
    # 4 matching steps on 4 pairs, 2 steps along time (the first in both directions
    # at once), 2 neighbours fused. Moving a state takes 4 lookups, one per row.
    before = [2] * 4 + [2] * 4
    assert sizes == before + [2 * 4] * 4 + [4] * 4 + [2] * 4 + [2] * 8


def test_coarse_flow_loss_prefers_the_larger_side_of_a_motion_edge() -> None:
    """One coarse vector over two motions must learn one of them, not their mean."""
    trainer = load_script("training/train_lrflow.py")
    true = torch.zeros(1, 2, 16, 16)
    true[:, 0, :, 10:] = 16  # 10 columns stand still, 6 move by 16 pixels
    ones = torch.ones(1, 1, 16, 16)

    def loss(vector: float) -> float:
        level = torch.zeros(1, 2, 1, 1)
        level[:, 0] = vector / 16
        flow = Flow(true, torch.zeros_like(true))
        out = FlowOutput(
            flow, torch.zeros(1, 1, 4, 4), torch.zeros(1, 2, 4, 4), [(level, 16)]
        )
        return float(
            trainer.flow_loss(out, true, ones, ones, ones.expand(1, 3, -1, -1))[0]
        )

    mean = 16 * 6 / 16
    assert loss(0) < loss(mean) < loss(16)


def load_script(name: str) -> Any:
    path = Path(__file__).resolve().parents[2] / "scripts" / name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_labels_leave_out_what_the_flow_network_cannot_find() -> None:
    script = load_script("training/train_lrflow.py")
    picture = clip(1, 96, 192)[:, 0]
    for shift, inside in ((10, 192 - 10), (80, 192 - 80)):  # content moves to the left

        def teacher(target: Tensor, source: Tensor, shift: int = shift) -> Tensor:
            flow = torch.zeros(1, 2, 96, 192)
            flow[:, 0] = shift if target is picture else -shift
            return flow

        moved = picture.roll(shift, -1)
        _, valid, visible = script.teacher_labels(teacher, picture, moved)
        assert visible[..., :inside].all() and not visible[..., inside:].any()
        # 80 px is beyond the search range, although it is visible
        assert valid[..., :inside].any() == (shift <= script.SEARCH)
        assert not valid[..., inside:].any()


def test_training_skips_outlier_steps() -> None:
    guard = load_script("training/train_lrflow.py").OutlierGuard()
    assert not any(guard(1.0 + i % 3) for i in range(100))
    assert guard(500.0) and guard(float("nan")) and guard(float("inf"))
    assert not guard(5.0)
    assert guard.skipped == 3


def test_converter_traces_at_a_size_the_network_needs_no_padding_for() -> None:
    assert "trgwin" in REQUIRE_32_HW
    assert all(32 % make(scale=scale).align == 0 for scale in (1, 2, 4))


def fixed_size_stream(tmp_path: Path) -> tuple[Any, dict[str, list[int]]]:
    """The graph of an exported stream step, and the shape of every tensor in it."""
    onnx = pytest.importorskip("onnx")
    file = tmp_path / "stream.onnx"
    load_script("onnx/export_trgwin_stream.py").export_stream(
        make(scale=2), file, size=(64, 96)
    )
    model = onnx.shape_inference.infer_shapes(onnx.load(str(file)), data_prop=True)
    shapes = {
        v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
        for v in model.graph.value_info
    }
    return model.graph, shapes


def test_fixed_size_onnx_slices_no_single_pixel(tmp_path: Path) -> None:
    """DirectML can't compile a graph that cuts a 1x1 picture out of a larger one
    ("The parameter is incorrect"), though ONNX Runtime's CPU runs it."""
    graph, shapes = fixed_size_stream(tmp_path)
    slices = [n for n in graph.node if n.op_type == "Slice"]
    assert any(len(shapes.get(n.output[0], [])) == 4 for n in slices)
    for node in slices:
        shape = shapes.get(node.output[0], [])
        assert len(shape) != 4 or shape[2:] != [1, 1], node.name


def test_onnx_adds_no_number_per_batch_entry_to_a_convolution(tmp_path: Path) -> None:
    """TensorRT 11.5 can't build it: "Accumulator and output must have the same
    dimensions"."""
    graph, shapes = fixed_size_stream(tmp_path)
    convolved = {n.output[0] for n in graph.node if n.op_type == "Conv"}
    checked = 0
    for node in graph.node:
        if node.op_type != "Add" or not convolved & {*node.input}:
            continue
        for name in node.input:
            shape = shapes.get(name, [])
            checked += len(shape) == 4
            assert len(shape) != 4 or shape[0] == 1 or shape[1:] != [1, 1, 1], node.name
    assert checked > 10


def test_stream_onnx(tmp_path: Path) -> None:
    """Two calls of the exported step match the network, the second one fed with the
    first one's state."""
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    export = load_script("onnx/export_trgwin_stream.py")
    net = make(scale=2)
    file = tmp_path / "stream.onnx"
    export.export_stream(net, file, frames=2, lookahead=1, fast_warp=False)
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


@pytest.mark.parametrize("dtype", ["fp32", "bf16"])
def test_fast_warp_keeps_its_coordinates_exact(tmp_path: Path, dtype: str) -> None:
    """GridSample gives the same frames, and a bf16 graph still computes its
    coordinates in fp32."""
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    export = load_script("onnx/export_trgwin_stream.py")
    net = make()
    file = tmp_path / "stream.onnx"
    size = (64, 96)
    export.export_stream(net, file, frames=1, lookahead=1, size=size)
    model = onnx.load(str(file))
    keep = export.coordinate_nodes(model)
    warps = [n for n in model.graph.node if n.op_type == "GridSample"]
    assert warps
    assert len(keep) < 40 * len(warps)  # the coordinates, not the network behind them
    # the picture's way to the output stays fp32 as well, up to the last convolution
    picture = {n.name: n.op_type for n in model.graph.node}
    ops = [picture[name] for name in export.picture_nodes(model)]
    assert "Add" in ops and "Conv" not in ops and len(ops) < 40
    if dtype == "fp32":
        x, state = clip(3, *size).flatten(1, 2), torch.rand(1, net.state_ch + 1, *size)
        state[:, -1:] = 1
        session = ort.InferenceSession(str(file), providers=["CPUExecutionProvider"])
        out, _ = session.run(None, {"frames": x.numpy(), "state": state.numpy()})
        with torch.no_grad():
            expected, _ = net.forward_stream(clip(3, *size), state, lookahead=1)
        np.testing.assert_allclose(out, expected.flatten(1, 2).numpy(), atol=5e-4)
        return
    convert = pytest.importorskip("convert_to_onnx")
    model = convert.convert_onnx_to_low_precision(
        str(file), True, dtype, 22, "auto", keep, ["GridSample"]
    )
    types = {
        v.name: v.type.tensor_type.elem_type
        for v in onnx.shape_inference.infer_shapes(model).graph.value_info
    }
    made_by = {out: n for n in model.graph.node for out in n.output}
    for node in model.graph.node:
        if node.op_type == "GridSample":
            todo, seen = [node.input[1]], 0
            while todo:
                source = made_by.get(todo.pop())
                if source is None or source.op_type in ("Split", "Slice", "Cast"):
                    continue
                kind = types.get(source.output[0])
                assert kind != onnx.TensorProto.BFLOAT16, source.name
                seen += kind == onnx.TensorProto.FLOAT
                todo += source.input
            assert seen >= 4
            # it samples in fp32, not only from fp32 coordinates
            assert types.get(node.input[0]) != onnx.TensorProto.BFLOAT16


# --- sliders and the second pass ---------------------------------------------------


def make_sliders(**kwargs: Any) -> TRGWIN:
    """A small network whose sliders do something, as after training."""
    net = make(scale=2, sliders=True, **kwargs)
    assert net.sliders is not None
    torch.nn.init.normal_(net.sliders.to_scales.weight, std=0.05)
    return net


@torch.no_grad()
def test_sliders_start_as_the_network_without_them() -> None:
    plain, net = make(scale=2), make(scale=2, sliders=True)
    missing = net.load_state_dict(plain.state_dict(), strict=False).missing_keys
    assert missing and all(k.startswith("sliders.") for k in missing)
    x = clip(5, 48, 64)
    for values in ([1.0, 1.0, 1.0], [0.0, 1.5, 0.2]):
        torch.testing.assert_close(net(x, sliders=torch.tensor([values])), plain(x))


@torch.no_grad()
def test_every_clip_has_its_own_slider_values() -> None:
    net = make_sliders(output="sequence", lookahead=1)
    x = torch.cat([clip(4, 48, 64), clip(4, 48, 64).flip(-1)])
    values = torch.tensor([[1.0, 1.0, 1.0], [0.2, 1.4, 0.0]])
    both = net(x, sliders=values)
    for i in range(2):
        alone = net(x[i : i + 1], sliders=values[i : i + 1])
        torch.testing.assert_close(both[i : i + 1], alone, atol=1e-5, rtol=0)
    # the normal values are used when none are given
    torch.testing.assert_close(net(x[:1]), both[:1], atol=1e-5, rtol=0)
    assert (net(x[1:]) - both[1:]).abs().max() > 1e-3


@torch.no_grad()
def test_sliders_leave_the_carried_state_alone() -> None:
    net = make_sliders()
    x, state = clip(4, 48, 64), torch.zeros(1, net.stream_state_ch, 48, 64)
    results = [
        net.forward_stream(x, state, 1, torch.tensor([v]))
        for v in ([1.0, 1.0, 1.0], [0.0, 0.0, 0.0])
    ]
    assert (results[0][0] - results[1][0]).abs().max() > 1e-3
    torch.testing.assert_close(results[0][1], results[1][1])


@torch.no_grad()
@pytest.mark.parametrize("scale", [1, 2])
def test_second_pass_is_the_mean_with_a_moved_picture(scale: int) -> None:
    one, two = make(scale=scale), make(scale=scale, passes=2)
    two.load_state_dict(one.state_dict())
    x = clip(5, 64, 96)
    n = 2 // scale
    moved = torch.cat([x[..., :1]] * n + [x[..., :-n]], dim=-1)
    first, second = one(x), one(moved)
    want = (first[..., : -n * scale] + second[..., n * scale :]) / 2
    got = two(x)
    torch.testing.assert_close(got[..., : -n * scale], want)
    torch.testing.assert_close(got[..., -n * scale :], first[..., -n * scale :])
    two.train()  # training needs the plain picture
    assert two.pass_shift and two(x).shape == first.shape


def test_second_pass_above_2x_changes_nothing() -> None:
    net = make(scale=4, passes=2)
    assert net.pass_shift == 0 and net.stream_state_ch == net.state_ch + 1


@pytest.mark.parametrize("block", [2, 4])
def test_smooth_blocks_removes_what_repeats_and_keeps_the_rest(block: int) -> None:
    pattern = torch.rand(1, 3, block, block).repeat(1, 1, 8, 8)
    out = smooth_blocks(pattern, block)[..., block:-block, block:-block]
    mean = pattern.mean((-2, -1), keepdim=True).expand_as(out)
    torch.testing.assert_close(out, mean)
    ramp = torch.arange(32.0).expand(1, 1, 32, 32)
    inside = slice(block, -block)
    torch.testing.assert_close(
        smooth_blocks(ramp, block)[..., inside], ramp[..., inside]
    )


@torch.no_grad()
@pytest.mark.parametrize("scale", [1, 2, 4])
def test_smooth_joins_load_older_weights(scale: int) -> None:
    old, new = make(scale=scale), make(scale=scale, smooth_joins=True)
    new.load_state_dict(old.state_dict())
    x = clip(5, 64, 96)
    assert torch.equal(old(x), new(x)) == (scale == 4)


def test_slider_options_that_do_not_fit() -> None:
    with pytest.raises(ValueError, match="slider_values"):
        make(sliders=True, slider_values=[1.0])
    with pytest.raises(ValueError, match="passes"):
        make(passes=3)
    with pytest.raises(ValueError, match="output"):
        make(passes=2, output="sequence")
    with pytest.raises(ValueError, match="no sliders"):
        make()(clip(5, 32, 32), sliders=torch.ones(1, 3))


@pytest.mark.parametrize("fixed", [False, True])
def test_stream_onnx_with_sliders_and_two_passes(tmp_path: Path, fixed: bool) -> None:
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    export = load_script("onnx/export_trgwin_stream.py")
    values = [0.3, 1.4, 0.5]
    start = values if fixed else [1.0, 1.0, 1.0]
    net = make_sliders(passes=2, slider_values=start, smooth_joins=fixed)
    file = tmp_path / "stream.onnx"
    export.export_stream(
        net, file, frames=2, lookahead=1, fast_warp=False, fix_sliders=fixed
    )
    assert {n.op_type for n in onnx.load(str(file)).graph.node} <= DIRECTML_OPS | {
        "Gemm"
    }
    session = ort.InferenceSession(str(file), providers=["CPUExecutionProvider"])
    x = clip(5, 48, 80)
    got = np.zeros((1, net.stream_state_ch, 48, 80), np.float32)
    want = torch.zeros(got.shape)
    sliders = torch.tensor([values])
    for frames in (torch.cat([x[:, :1], x[:, :3]], dim=1), x[:, 1:5]):
        inputs = {"frames": frames.flatten(1, 2).numpy(), "state": got}
        if not fixed:
            inputs["sliders"] = sliders.numpy()
        out, got = session.run(None, inputs)
        with torch.no_grad():
            expected, want = net.forward_stream(frames, want, 1, sliders)
        assert out.shape == (1, 6, 96, 160)
        np.testing.assert_allclose(out, expected.flatten(1, 2).numpy(), atol=5e-4)
        np.testing.assert_allclose(got, want.numpy(), atol=2e-3)
