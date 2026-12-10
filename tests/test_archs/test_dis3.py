import copy
from collections.abc import Callable
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn
from traiNNer.archs.dis3_arch import (
    DIS3,
    ECB,
    LinearBase,
    dis3_f32,
    dis3_m,
    dis3_s,
    dis3_u24,
    dis3_u32,
    dis3_u48,
    dis3_u64,
    fold_unshuffle_kernel,
    unfold_unshuffle_kernel,
)

PRESETS: list[Callable[..., DIS3]] = [
    dis3_u24,
    dis3_u32,
    dis3_u48,
    dis3_u64,
    dis3_f32,
    dis3_s,
    dis3_m,
]
DEPLOY_OPS = {"Conv", "PRelu", "Add", "DepthToSpace", "Resize", "Constant"}


def _randomise_slopes(model: nn.Module) -> None:
    # PReLU slopes away from the 0.25 init, so a wrong slope order shows
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, nn.PReLU):
                m.weight.uniform_(-0.5, 0.5)


def _small(factory: Callable[..., DIS3], **kw: object) -> DIS3:
    # Keep the preset's stem/skip layout but shrink it for CPU test speed.
    return factory(num_features=8, num_convs=2, **kw)


@pytest.mark.parametrize("factory", PRESETS, ids=lambda f: f.__name__)
@pytest.mark.parametrize("scale", [1, 2])
@pytest.mark.parametrize("hw", [(16, 16), (17, 13)])
def test_dis3_deploy_equivalence(
    factory: Callable[..., DIS3], scale: int, hw: tuple[int, int]
) -> None:
    torch.manual_seed(0)
    model = factory(scale=scale)
    _randomise_slopes(model)
    x = torch.rand(1, 3, *hw)
    with torch.no_grad():
        y_train = model.train()(x)
        assert y_train.shape == (1, 3, hw[0] * scale, hw[1] * scale)
        y_eval = model.eval()(x)
        deploy = copy.deepcopy(model).switch_to_deploy()
        y_deploy = deploy(x)
    torch.testing.assert_close(y_eval, y_train, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(y_deploy, y_train, atol=1e-4, rtol=1e-4)


def test_dis3_unshuffle_fold_is_exact() -> None:
    torch.manual_seed(0)
    k = torch.randn(5, 12, 3, 3, dtype=torch.float64)
    b = torch.randn(5, dtype=torch.float64)
    x = torch.randn(2, 3, 10, 14, dtype=torch.float64)
    ref = F.conv2d(F.pixel_unshuffle(x, 2), k, b, padding=1)
    k6 = fold_unshuffle_kernel(k, 2)
    assert k6.shape == (5, 3, 6, 6)
    got = F.conv2d(x, k6, b, stride=2, padding=2)
    torch.testing.assert_close(got, ref, atol=1e-12, rtol=0)
    torch.testing.assert_close(unfold_unshuffle_kernel(k6, 2), k)


def test_dis3_odd_size_matches_edge_padded_even() -> None:
    # Odd sizes: the stem pads by edge replication, then crops.
    torch.manual_seed(0)
    model = _small(dis3_u24).eval()
    x = torch.rand(1, 3, 15, 21)
    with torch.no_grad():
        y = model(x)
        y_pad = model(F.pad(x, (0, 1, 0, 1), mode="replicate"))
    assert y.shape == x.shape
    torch.testing.assert_close(y, y_pad[..., :15, :21])


@pytest.mark.parametrize("unshuffle", [False, True])
@pytest.mark.parametrize("scale", [2, 3, 4])
def test_dis3_learned_base_starts_bilinear(unshuffle: bool, scale: int) -> None:
    base = LinearBase(3, 3, scale, 2 if unshuffle else 1)
    shuffle = nn.PixelShuffle(scale * base.stem)
    x = torch.rand(1, 3, 20, 24)
    with torch.no_grad():
        got = shuffle(base(x))
    ref = F.interpolate(x, scale_factor=scale, mode="bilinear", align_corners=False)
    c = 2 * scale * base.stem  # border: zero padding vs interpolate's clamp
    torch.testing.assert_close(got[..., c:-c, c:-c], ref[..., c:-c, c:-c])


@pytest.mark.parametrize("unshuffle", [False, True])
def test_dis3_learned_base_deploy_equivalence(unshuffle: bool) -> None:
    torch.manual_seed(0)
    model = DIS3(
        num_features=8, num_convs=2, scale=2, unshuffle=unshuffle, learned_base=True
    )
    _randomise_slopes(model)
    x = torch.rand(1, 3, 13, 18)
    with torch.no_grad():
        y_train = model.train()(x)
        y_deploy = copy.deepcopy(model).switch_to_deploy()(x)
    assert y_train.shape == (1, 3, 26, 36)
    torch.testing.assert_close(y_deploy, y_train, atol=1e-4, rtol=1e-4)
    with pytest.raises(ValueError, match="scale > 1"):
        DIS3(scale=1, learned_base=True)


def _fused_copy(model: DIS3) -> DIS3:
    fused = copy.deepcopy(model)
    for m in fused.modules():
        if isinstance(m, ECB):
            m.fused_train = True
    return fused


@pytest.mark.parametrize(
    "kwargs",
    [
        {"unshuffle": True, "scale": 1},
        {"unshuffle": False, "scale": 2, "learned_base": True},
        {"unshuffle": True, "scale": 2},
    ],
    ids=str,
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_dis3_fused_train_matches_branch_forward_and_grads(
    kwargs: dict[str, object], dtype: torch.dtype
) -> None:
    torch.manual_seed(0)
    model = DIS3(num_features=12, num_convs=3, **kwargs).to(dtype).train()  # type: ignore[arg-type]
    _randomise_slopes(model)
    fused = _fused_copy(model)
    x = torch.rand(2, 3, 18, 22, dtype=dtype)
    gt = torch.rand(2, 3, 18 * model.scale, 22 * model.scale, dtype=dtype)

    outs = []
    grads = []
    for net in (model, fused):
        y = net(x)
        F.l1_loss(y, gt).backward()
        outs.append(y.detach())
        grads.append({n: p.grad.clone() for n, p in net.named_parameters()})  # type: ignore[union-attr]

    tol = 1e-5 if dtype == torch.float32 else 1e-12
    assert (outs[0] - outs[1]).abs().max().item() < tol
    assert grads[0].keys() == grads[1].keys()
    # Relative per tensor, with a floor: some gradients are exactly zero in
    # theory (the bias before a zero-sum edge filter) and rounding noise there.
    floor = 1e-4 * max(g.abs().max().item() for g in grads[0].values())
    rtol = 1e-4 if dtype == torch.float32 else 1e-10
    for name, g in grads[0].items():
        scale = max(g.abs().max().item(), floor)
        diff = (g - grads[1][name]).abs().max().item()
        assert diff / scale < rtol, name


def test_dis3_fused_train_flag_reaches_every_ecb() -> None:
    model = dis3_u24(num_features=8, num_convs=2, fused_train=True)
    ecbs = [m for m in model.modules() if isinstance(m, ECB)]
    assert ecbs
    assert all(m.fused_train for m in ecbs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"unshuffle": True, "scale": 1},
        {"unshuffle": True, "scale": 2, "learned_base": True},
        {"unshuffle": False, "scale": 2},
    ],
    ids=str,
)
def test_dis3_onnx_graph_is_plain_and_matches(
    kwargs: dict[str, object], tmp_path: Path
) -> None:
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    torch.manual_seed(0)
    model = DIS3(num_features=8, num_convs=2, **kwargs)  # type: ignore[arg-type]
    _randomise_slopes(model)
    model.switch_to_deploy().eval()
    x = torch.rand(1, 3, 24, 32)
    path = tmp_path / "dis3.onnx"
    torch.onnx.export(
        model,
        (x,),
        str(path),
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {2: "h", 3: "w"}, "output": {2: "ho", 3: "wo"}},
        opset_version=17,
        dynamo=False,
    )
    proto = onnx.load(str(path))
    ops = {n.op_type for n in proto.graph.node}
    assert ops <= DEPLOY_OPS, ops - DEPLOY_OPS
    convs = [n for n in proto.graph.node if n.op_type == "Conv"]
    strided = [
        n
        for n in convs
        if any(a.name == "strides" and list(a.ints) == [2, 2] for a in n.attribute)
    ]
    expected = (1 + bool(kwargs.get("learned_base"))) if kwargs["unshuffle"] else 0
    assert len(strided) == expected

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    x2 = torch.rand(1, 3, 40, 26)  # other (even) size: dynamic axes
    with torch.no_grad():
        ref = model(x2).numpy()
    got = sess.run(None, {"input": x2.numpy()})[0]
    assert abs(got - ref).max() < 1e-4


def test_dis3_deploy_loads_training_checkpoint_and_rejects_reverse() -> None:
    torch.manual_seed(0)
    kw = {"num_features": 8, "num_convs": 2, "scale": 2, "learned_base": True}
    train_net = dis3_u24(**kw).eval()  # type: ignore[arg-type]
    _randomise_slopes(train_net)
    x = torch.rand(1, 3, 14, 18)
    with torch.no_grad():
        ref = train_net(x)

    deploy_net = dis3_u24(**kw, deploy=True)  # type: ignore[arg-type]
    deploy_net.load_state_dict(train_net.state_dict(), strict=True)
    with torch.no_grad():
        torch.testing.assert_close(deploy_net(x), ref, atol=1e-4, rtol=1e-4)

    with pytest.raises(RuntimeError, match="already fused"):
        dis3_u24(**kw).load_state_dict(deploy_net.state_dict())  # type: ignore[arg-type]


def test_dis3_cache_rep_params_is_exact_and_scoped() -> None:
    torch.manual_seed(0)
    model = _small(dis3_u24).eval()
    x = torch.rand(1, 3, 16, 16)
    with torch.no_grad():
        ref = model(x)
        with model.cache_rep_params():
            torch.testing.assert_close(model(x), ref)
            assert model.head._rep_cache is not None  # noqa: SLF001
    assert model.head._rep_cache is None  # noqa: SLF001


def conv_macs_per_output_pixel(model: nn.Module, h: int = 64, w: int = 64) -> float:
    macs = 0

    def hook(m: nn.Module, _inp: object, out: torch.Tensor) -> None:
        nonlocal macs
        assert isinstance(m, nn.Conv2d)
        k = m.weight.shape[1] * m.weight.shape[2] * m.weight.shape[3]
        macs += out.shape[1] * out.shape[2] * out.shape[3] * k

    handles = [
        m.register_forward_hook(hook)
        for m in model.modules()
        if isinstance(m, nn.Conv2d)
    ]
    with torch.no_grad():
        out = model(torch.rand(1, 3, h, w))
    for handle in handles:
        handle.remove()
    return macs / (out.shape[2] * out.shape[3])


# MACs per output pixel of the fused 1x presets, from the DIS3 plan
# (deploy/plans/dis3-plan.md in the DIS workspace).
PLAN_TABLE_1X = {
    "dis3_u24": 7776,
    "dis3_u32": 24768,
    "dis3_u48": 54432,
    "dis3_u64": 77184,
    "dis3_f32": 93888,
    "dis3_s": 7776,
}


@pytest.mark.parametrize("factory", PRESETS, ids=lambda f: f.__name__)
def test_dis3_preset_macs(factory: Callable[..., DIS3]) -> None:
    name = factory.__name__
    if name == "dis3_m":
        # 2x tier: per LR pixel 65448 (24f, 12 body convs)
        model = factory(scale=2).switch_to_deploy()
        assert conv_macs_per_output_pixel(model) * 4 == 65448
        return
    model = factory(scale=1).switch_to_deploy()
    assert conv_macs_per_output_pixel(model) == PLAN_TABLE_1X[name]
    if name == "dis3_s":
        model2 = factory(scale=2).switch_to_deploy()
        assert conv_macs_per_output_pixel(model2) * 4 == 9072
