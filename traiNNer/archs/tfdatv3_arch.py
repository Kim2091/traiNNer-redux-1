"""TFDATv3: recurrent temporal FDAT with its own optical flow for degraded video.

A light propagation cell runs along time in both directions with one set of
weights, and the heavy trunk runs once per output frame::

    h[t] = cell(s[t], warp(h[t-1]))                     past chain, causal
    b[t] = cell(s[t], warp(b[t+1]))                     future chain, same weights
    y[t] = trunk(fuse(s[t]; warp(h[t-1]), warp(b[t+1])) + shrink(x[t]))
    out[t] = x[t] + grow(y[t], x[t]; warp(h, x at t-1), warp(b, x at t+1))

``s`` are per-frame features, ``x`` the frames. Both chains use the same state
format, so one network covers a centred window (TFDATv2's contract), a whole clip,
and a stream that carries ``h`` and reads a few frames ahead.

The trunk sees blocks of up to 4x4 pixels, which is too coarse to keep and line up
small details. So layers at full and half size (``FullSizePath``: ``shrink`` and
``grow``) run around it for the output frame. The state also holds a few channels that
are never packed into blocks (``PixelMemory``), and ``grow`` reads them, and the
neighbouring frames, pixel by pixel.

The trunk's own blocks (``LeanBlock``) and the path came out of a comparison of twelve
single-frame networks. TFDATv2's trunk is still there: ``blocks: fdat`` with
``full_size_path: false``.

Everything here is meant to survive a blanket FP32 -> BF16/FP16 conversion of the
exported graph: absolute coordinates are integers, and flow is always kept as an
integer part plus a small remainder (see ``Flow``). The exported ops are plain
Conv, MatMul, Gather, Slice, Pad, Resize, Softmax and the like, with no GridSample,
deformable convolution, control flow or custom kernels.

FDAT blocks: https://github.com/stinkybread/fdat/blob/main/fdat.py
The null key and the alignment cues as attention bias follow RDUAL:
https://github.com/Rift73/RDUAL
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

import torch
import torch.nn.functional as F  # noqa: N812
from spandrel.__helpers.model_descriptor import StateDict
from spandrel.util.timm import DropPath
from torch import Tensor, nn
from torch.nn.init import trunc_normal_
from torch.utils.checkpoint import checkpoint

from traiNNer.archs.arch_util import SampleMods3, UniUpsampleV3
from traiNNer.utils.registry import ARCH_REGISTRY

FLOW_STRIDE = 4  # LRFlow's finest level, in LR pixels
N_CUES = 4
# Cubic sampling can amplify a pattern by up to 6% per step. With this much carried over
# at most, a pixel memory can't grow over a long stream (0.9 * 1.06 < 1).
MEMORY_KEEP = 0.9


# --- sampling -----------------------------------------------------------------


class Flow(NamedTuple):
    """Backward flow in pixels, as ``base + res``.

    ``base`` holds whole pixels (exact in BF16 up to 256, and at any multiple of a
    power of two above) and ``res`` the small remainder. Their sum would lose its
    sub-pixel part in BF16 (steps of 1/8 px at 16 px of motion), so it is only
    formed for losses.
    """

    base: Tensor
    res: Tensor

    def total(self) -> Tensor:
        return self.base + self.res


def _like(x: Tensor, other: Tensor) -> Tensor:
    """``x`` in the type of ``other``. Leaves no Cast behind when nothing changes: the
    exporter writes one for every ``to()``, and FP16 converters stumble over it."""
    return x if x.dtype == other.dtype else x.to(other.dtype)


def _split(base: Tensor, res: Tensor) -> Flow:
    """Move whole pixels from ``res`` to ``base``, leaving ``res`` in [-0.5, 0.5]."""
    whole = torch.floor(res + 0.5).detach()
    return Flow(base + whole, res - whole)


def _lookup(x: Tensor, ix: Tensor, iy: Tensor) -> Tensor:
    """``x`` (B, C, H, W) at whole pixels ``ix`` (B, K, H, W) and ``iy`` (the same, or
    K = 1 for one row), int32, clamped to the frame. Returns (B*H*W, K, C). One Gather with one index per point (not
    per channel)."""
    b, c, h, w = x.shape
    k = ix.shape[1]
    zero = torch.zeros(1, dtype=torch.int32, device=x.device)
    right = torch.full((1,), w - 1, dtype=torch.int32, device=x.device)
    bottom = torch.full((1,), h - 1, dtype=torch.int32, device=x.device)
    ix = torch.minimum(torch.maximum(ix, zero), right)
    iy = torch.minimum(torch.maximum(iy, zero), bottom)
    batch = torch.arange(b, dtype=torch.int32, device=x.device).view(b, 1, 1, 1)
    batch = batch * (h * w)
    index = (iy * w + ix + batch).permute(0, 2, 3, 1).reshape(-1)
    return x.permute(0, 2, 3, 1).reshape(-1, c).index_select(0, index).view(-1, k, c)


def _pixel_grid(x: Tensor) -> tuple[Tensor, Tensor]:
    """Integer x and y of every pixel, broadcastable to (B, K, H, W)."""
    h, w = x.shape[-2:]
    return (
        torch.arange(w, dtype=torch.int32, device=x.device).view(1, 1, 1, w),
        torch.arange(h, dtype=torch.int32, device=x.device).view(1, 1, h, 1),
    )


def _in_parts(fn: Callable[..., Tensor], parts: int, *args: Tensor) -> Tensor:
    """``fn`` on a batch of ``parts`` equal parts (a part per frame pair), one after
    the other.

    For the per-pixel lookups, whose intermediate is many times the size of their
    result: at 1080p, nine frame pairs at once would need 1.9 GB for one of them in
    BF16. Only for inference: training keeps every intermediate anyway.
    """
    if parts == 1:
        return fn(*args)
    split = [_split_parts(a, parts) for a in args]
    return torch.cat([fn(*(a[i] for a in split)) for i in range(parts)])


def warp(x: Tensor, flow: Flow, parts: int = 1) -> Tensor:
    """Bilinear backward warp of ``x`` (B, C, H, W), replicating the border."""
    return _in_parts(_warp, parts, x, flow.base, flow.res)


def warp_sharp(x: Tensor, flow: Flow, parts: int = 1) -> Tensor:
    """Bicubic backward warp (the kernel of ``F.grid_sample``), replicating the border.

    For what is carried from frame to frame and so gets resampled at every step: four
    bilinear steps leave about 30% of the detail near 3 pixels in size, four of these
    about 90%.
    """
    return _in_parts(_warp_sharp, parts, x, flow.base, flow.res)


def _sample_point(x: Tensor, base: Tensor, res: Tensor) -> tuple[Tensor, ...]:
    """Whole pixel ``x0``, ``y0`` (int32) and remainder ``dx``, ``dy`` in [0, 1)."""
    xx, yy = _pixel_grid(x)
    low = torch.floor(res)
    dx, dy = (res - low).chunk(2, dim=1)
    bx, by = (base.int() + low.int()).chunk(2, dim=1)
    return xx + bx, yy + by, dx, dy


def _warp(x: Tensor, base: Tensor, res: Tensor) -> Tensor:
    b, c, h, w = x.shape
    x0, y0, dx, dy = _sample_point(x, base, res)
    points = _lookup(
        x,
        torch.cat([x0, x0 + 1, x0, x0 + 1], dim=1),
        torch.cat([y0, y0, y0 + 1, y0 + 1], dim=1),
    )
    weights = torch.cat(
        [(1 - dx) * (1 - dy), dx * (1 - dy), (1 - dx) * dy, dx * dy], dim=1
    )
    weights = _like(weights.permute(0, 2, 3, 1).reshape(-1, 4, 1), x)
    return (points * weights).sum(dim=1).view(b, h, w, c).permute(0, 3, 1, 2)


def _cubic(t: Tensor) -> list[Tensor]:
    """Weights of the pixels at -1, 0, 1 and 2 for a position ``t`` in [0, 1)."""
    a, u = -0.75, 1 - t
    outer, last = a * t * u * u, a * u * t * t
    inner = ((a + 2) * t - (a + 3)) * t * t + 1
    # as the rest to 1, so that rounding can't change the brightness
    return [outer, inner, 1 - outer - inner - last, last]


def _warp_sharp(x: Tensor, base: Tensor, res: Tensor) -> Tensor:
    b, c, h, w = x.shape
    x0, y0, dx, dy = _sample_point(x, base, res)
    columns = torch.cat([x0 - 1, x0, x0 + 1, x0 + 2], dim=1)
    across = torch.cat(_cubic(dx), dim=1)
    out: Tensor | None = None
    # Row by row: all 16 points at once would need four times the memory.
    for i, down in enumerate(_cubic(dy)):
        points = _lookup(x, columns, y0 + (i - 1))
        weights = (across * down).permute(0, 2, 3, 1).reshape(-1, 4, 1)
        row = (points * _like(weights, x)).sum(dim=1)
        out = row if out is None else out + row
    assert out is not None
    return out.view(b, h, w, c).permute(0, 3, 1, 2)


def _shifts(x: Tensor, radius: int) -> list[Tensor]:
    """``x`` shifted by every offset within ``radius``, row by row, border replicated."""
    h, w = x.shape[-2:]
    p = F.pad(x, (radius,) * 4, mode="replicate")
    n = 2 * radius + 1
    return [p[:, :, dy : dy + h, dx : dx + w] for dy in range(n) for dx in range(n)]


def _up_nearest(x: Tensor, scale: int) -> Tensor:
    return F.interpolate(x, scale_factor=float(scale), mode="nearest")


# Written out because PyTorch's ONNX exporter fixes height and width to the traced
# size in pixel_unshuffle and unflatten.


def _unshuffle(x: Tensor, r: int) -> Tensor:
    if r == 1:
        return x
    b, c, h, w = x.shape
    x = x.reshape(b, c, h // r, r, w // r, r).permute(0, 1, 3, 5, 2, 4)
    return x.reshape(b, c * r * r, h // r, w // r)


def _merge_time(x: Tensor) -> Tensor:
    """(B, T, C, H, W) -> (B*T, C, H, W)."""
    c, h, w = x.shape[2:]
    return x.reshape(-1, c, h, w)


def _split_time(x: Tensor, t: int) -> Tensor:
    """(B*T, C, H, W) -> (B, T, C, H, W)."""
    c, h, w = x.shape[1:]
    return x.reshape(-1, t, c, h, w)


def _split_parts(x: Tensor, n: int) -> Tensor:
    """(N*B, C, H, W) -> (N, B, C, H, W)."""
    c, h, w = x.shape[1:]
    return x.reshape(n, -1, c, h, w)


# --- optical flow -------------------------------------------------------------


class _ResConv(nn.Module):
    def __init__(self, ch: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, 3, 1, 1)
        self.conv2 = nn.Conv2d(ch, ch, 3, 1, 1)

    def forward(self, x: Tensor) -> Tensor:
        y = self.conv1(F.leaky_relu(x, 0.2))
        return x + self.conv2(F.leaky_relu(y, 0.2))


class FlowOutput(NamedTuple):
    flow: Flow  # LR resolution, LR pixels
    cues: Tensor  # (B, N_CUES, H/4, W/4), see LRFlow
    reliability: Tensor  # (B, 2, H/4, W/4): log error in LR pixels, occlusion logit
    levels: list[tuple[Tensor, int]]  # every refinement's flow (level pixels, stride)


class _MatchLevel(nn.Module):
    """One pyramid level: measure the match, then correct it.

    Compares the target pixel with every source pixel within ``radius`` of where
    the current flow points (cosine similarity, looked up per pixel, so a motion
    edge doesn't mix two motions). The match is the similarity-weighted mean offset;
    a learned gate chooses per pixel between it and the flow handed down from the
    coarser level, which is what flat areas need, and a small correction is added.
    """

    def __init__(
        self, ctx_ch: int, hidden: int, coarse_hidden: int, radius: int, n_res: int
    ) -> None:
        super().__init__()
        self.radius = radius
        axis = torch.arange(-radius, radius + 1, dtype=torch.int32)
        oy, ox = torch.meshgrid(axis, axis, indexing="ij")
        k = ox.numel()
        self.register_buffer("ox", ox.reshape(1, k, 1, 1), persistent=False)
        self.register_buffer("oy", oy.reshape(1, k, 1, 1), persistent=False)
        self.register_buffer(
            "offsets",
            torch.stack([ox.flatten(), oy.flatten()]).view(2, k, 1, 1).float(),
            persistent=False,
        )
        self.ox: Tensor
        self.oy: Tensor
        self.offsets: Tensor
        self.log_temp = nn.Parameter(torch.tensor(math.log(20.0)))
        self.body = nn.Sequential(
            nn.Conv2d(k + ctx_ch + 5 + coarse_hidden, hidden, 3, 1, 1),
            *[_ResConv(hidden) for _ in range(n_res)],
            nn.LeakyReLU(0.2),
        )
        self.head = nn.Conv2d(hidden, 3, 3, 1, 1)  # gate, correction x and y

    def _similarity(self, source: Tensor, target: Tensor, base: Tensor) -> Tensor:
        """(B, K, H, W): every target pixel against its K candidates."""
        b, c, h, w = target.shape
        xx, yy = _pixel_grid(target)
        bx, by = base.int().chunk(2, dim=1)
        near = _lookup(source, xx + bx + self.ox, yy + by + self.oy)  # (N, K, C)
        corr = near @ target.permute(0, 2, 3, 1).reshape(-1, c, 1)
        return corr.view(b, h, w, -1).permute(0, 3, 1, 2)

    def forward(
        self,
        source: Tensor,
        target: Tensor,
        ctx: Tensor,
        flow: Flow,
        coarse: Tensor | None,
        parts: int = 1,
    ) -> tuple[Flow, Tensor, Tensor]:
        corr = _in_parts(self._similarity, parts, source, target, flow.base)
        temp = self.log_temp.clamp(max=math.log(100.0)).exp()
        p = F.softmax(corr * temp, dim=1)
        match = F.conv2d(p, _like(self.offsets, p))
        quality = (p * corr).sum(dim=1, keepdim=True)

        seen = [corr, ctx, match / self.radius, flow.res, quality]
        if coarse is not None:
            seen.append(coarse)
        hidden = self.body(torch.cat(seen, dim=1))
        head = self.head(hidden)
        gate = torch.sigmoid(head[:, :1])
        res = gate * match + (1 - gate) * flow.res + head[:, 1:]
        return _split(flow.base, res), hidden, quality


class LRFlow(nn.Module):
    """Optical flow made to be read off degraded frames.

    Trained by distillation: a large flow network sees the clean frames, this one
    only their degraded versions (``scripts/training/train_lrflow.py``). What the
    design does for that:

    - Matching on learned, L2-normalised features, so brightness and contrast
      changes cancel, and noise or block edges can be trained out of the features.
      Coarse features are added into the finer ones: a small noisy patch is
      ambiguous without its surroundings.
    - Explicit matching over +-64 px at 1/16, +-24 px at 1/8 and +-8 px at 1/4, with
      no all-pairs volume, so memory grows with the frame's area and not its square.
    - Its own reliability estimate. Comparing the warped frame with the target says
      little when both carry different noise, so error and occlusion are predicted,
      supervised by the teacher's error and its forward-backward check.

    ``cues``: match similarity (-1..1), predicted log error (scaled to about -1..1),
    occlusion probability, out-of-frame flag.
    """

    def __init__(
        self,
        in_ch: int = 3,
        channels: Sequence[int] = (32, 48, 72, 96),
        match_channels: Sequence[int] = (32, 48, 64),
        radii: Sequence[int] = (2, 3, 4),
        iters: Sequence[int] = (1, 1, 2),
    ) -> None:
        """``match_channels``, ``radii`` and ``iters`` are for strides 4, 8 and 16."""
        super().__init__()
        c2, c4, c8, c16 = channels
        self.iters = tuple(iters)
        self.stem = nn.Sequential(nn.Conv2d(in_ch, c2, 3, 2, 1), _ResConv(c2))
        self.down = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LeakyReLU(0.2),
                    nn.Conv2d(a, b, 3, 2, 1),
                    *[_ResConv(b) for _ in range(n)],
                )
                for a, b, n in ((c2, c4, 2), (c4, c8, 2), (c8, c16, 3))
            ]
        )
        self.lateral = nn.ModuleList([nn.Conv2d(c8, c4, 1), nn.Conv2d(c16, c8, 1)])
        self.smooth = nn.ModuleList([_ResConv(c4), _ResConv(c8)])
        dims = (c4, c8, c16)
        self.to_match = nn.ModuleList(
            [nn.Conv2d(d, m, 1) for d, m in zip(dims, match_channels, strict=True)]
        )
        self.levels = nn.ModuleList(
            [
                _MatchLevel(c4, c4, c8, radii[0], 1),
                _MatchLevel(c8, c8, c16, radii[1], 1),
                _MatchLevel(c16, c16, 0, radii[2], 2),
            ]
        )
        self.up_mask = nn.Conv2d(c4, 9 * FLOW_STRIDE**2, 3, 1, 1)
        self.reliability = nn.Conv2d(c4, 2, 3, 1, 1)  # log error, occlusion logit
        self.init_weights()

    def init_weights(self) -> None:
        """He init: with a small-std init the coarse features vanish and the flow
        hardly learns."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, a=0.2, nonlinearity="leaky_relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        for m in self.modules():
            if isinstance(m, _ResConv):
                with torch.no_grad():
                    m.conv2.weight.mul_(0.1)
            elif isinstance(m, _MatchLevel):
                nn.init.zeros_(m.head.weight)
        for head in (self.up_mask, self.reliability):
            nn.init.zeros_(head.weight)

    def encode(self, frames: Tensor) -> list[Tensor]:
        """Features of RGB frames in 0..1 whose sides are multiples of 16: match
        features at strides 4, 8, 16, then context features at the same strides."""
        x = self.stem(frames - 0.5)
        f4 = self.down[0](x)
        f8 = self.down[1](f4)
        f16 = self.down[2](f8)
        f8 = self.smooth[1](f8 + _up_nearest(self.lateral[1](f16), 2))
        f4 = self.smooth[0](f4 + _up_nearest(self.lateral[0](f8), 2))
        ctx = [f4, f8, f16]
        match = []
        for f, proj in zip(ctx, self.to_match, strict=True):
            m = proj(f) * proj.out_channels**-0.5  # type: ignore[operator]  # sum of squares in FP16 range
            match.append(m / (m.square().sum(dim=1, keepdim=True) + 1e-4).sqrt())
        return [*match, *ctx]

    def _upsample(self, flow: Flow, logits: Tensor) -> Flow:
        """Convex x4 upsampling: every LR pixel mixes the 9 nearest coarse vectors,
        as differences to the centre's whole pixels."""
        b, _, h, w = logits.shape
        s2 = FLOW_STRIDE**2
        weight = F.softmax(logits.view(b, 9, s2 * h, w), dim=1).view(b, 9 * s2, h, w)
        out: Tensor | None = None
        near = zip(_shifts(flow.base, 1), _shifts(flow.res, 1), strict=True)
        for i, (base, res) in enumerate(near):
            wi = weight[:, i * s2 : (i + 1) * s2]
            vec = (base - flow.base) + res
            term = torch.cat([wi * vec[:, :1], wi * vec[:, 1:]], dim=1)
            out = term if out is None else out + term
        assert out is not None
        # at a motion edge a vector may come from a neighbour with a far different flow
        return _split(
            _up_nearest(flow.base * FLOW_STRIDE, FLOW_STRIDE),
            F.pixel_shuffle(out * FLOW_STRIDE, FLOW_STRIDE),
        )

    def estimate(
        self, source: Sequence[Tensor], target: Sequence[Tensor], pairs: int = 1
    ) -> FlowOutput:
        """Flow that warps the source frame onto the target, from ``encode``'s output.

        ``pairs``: the batch holds that many frame pairs, (pairs*B, ...).
        """
        parts = 1 if self.training else pairs
        coarse: Tensor | None = None
        zero = torch.zeros_like(target[2][:, :2])
        flow = Flow(zero, zero)
        quality = zero[:, :1]
        found: list[tuple[Tensor, int]] = []
        for level in (2, 1, 0):
            if coarse is not None:
                coarse = _up_nearest(coarse, 2)
                flow = _split(
                    _up_nearest(flow.base * 2, 2), _up_nearest(flow.res * 2, 2)
                )
            hidden = coarse
            for _ in range(self.iters[level]):
                flow, hidden, quality = self.levels[level](
                    source[level],
                    target[level],
                    target[3 + level],
                    flow,
                    coarse,
                    parts,
                )
                if self.training:
                    found.append((flow.total(), FLOW_STRIDE << level))
            coarse = hidden
        assert coarse is not None
        reliability = self.reliability(coarse)
        log_err, occ = reliability.chunk(2, dim=1)
        xx, yy = _pixel_grid(coarse)
        h, w = coarse.shape[-2:]
        px, py = flow.base.int().chunk(2, dim=1)
        px, py = xx + px, yy + py
        outside = (px < 0) | (px > w - 1) | (py < 0) | (py > h - 1)
        cues = torch.cat(
            [
                quality,
                torch.tanh(log_err * 0.25),
                torch.sigmoid(occ),
                torch.where(outside, quality.new_ones(()), quality.new_zeros(())),
            ],
            dim=1,
        )
        return FlowOutput(
            self._upsample(flow, self.up_mask(coarse)), cues, reliability, found
        )

    def forward(self, source: Tensor, target: Tensor) -> FlowOutput:
        return self.estimate(self.encode(source), self.encode(target))


def flow_smoothness(flow: Tensor, img: Tensor, edge_lambda: float = 10.0) -> Tensor:
    """Edge-aware first-order smoothness of a flow. Training only."""

    def grads(t: Tensor) -> tuple[Tensor, Tensor]:
        return (
            (t[:, :, :, 1:] - t[:, :, :, :-1]).abs().mean(1, keepdim=True),
            (t[:, :, 1:, :] - t[:, :, :-1, :]).abs().mean(1, keepdim=True),
        )

    fx, fy = grads(flow)
    ix, iy = grads(img)
    return (fx * torch.exp(-edge_lambda * ix)).mean() + (
        fy * torch.exp(-edge_lambda * iy)
    ).mean()


# --- FDAT blocks (state-dict compatible with TFDATv2 and FDAT) ------------------


class FastSpatialWindowAttention(nn.Module):
    """Window attention, optionally shifted by half a window with a plain roll."""

    def __init__(
        self,
        dim: int,
        window_size: int = 8,
        num_heads: int = 4,
        qkv_bias: bool = False,
        shift: bool = False,
    ) -> None:
        super().__init__()
        self.ws, self.nh = window_size, num_heads
        self.shift = window_size // 2 if shift else 0
        self.scale = (dim // num_heads) ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.bias = nn.Parameter(torch.zeros(num_heads, window_size**2, window_size**2))
        trunc_normal_(self.bias, std=0.02)

    def forward(self, x: Tensor, h: int, w: int) -> Tensor:
        b, _, c = x.shape
        ws, nh = self.ws, self.nh
        x = x.view(b, h, w, c)
        if self.shift:
            x = torch.roll(x, shifts=(-self.shift, -self.shift), dims=(1, 2))
        rows, cols = h // ws, w // ws
        x = x.view(b, rows, ws, cols, ws, c).permute(0, 1, 3, 2, 4, 5)
        x = x.contiguous().view(-1, ws * ws, c)
        qkv = self.qkv(x).view(-1, ws * ws, 3, nh, c // nh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn = F.softmax((q * self.scale) @ k.transpose(-2, -1) + self.bias, dim=-1)
        x = self.proj((attn @ v).transpose(1, 2).reshape(-1, ws * ws, c))
        x = x.view(b, rows, cols, ws, ws, c).permute(0, 1, 3, 2, 4, 5)
        x = x.contiguous().view(b, h, w, c)
        if self.shift:
            x = torch.roll(x, shifts=(self.shift, self.shift), dims=(1, 2))
        return x.reshape(b, h * w, c)


class FastChannelAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4, qkv_bias: bool = False) -> None:
        super().__init__()
        self.nh = num_heads
        self.temp = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: Tensor, h: int, w: int) -> Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).view(b, n, 3, self.nh, c // self.nh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        # normalize() cancels this factor. In FP16 it keeps both the squares and their
        # sum over the whole frame in range, up to 1080p at 4x. It is a constant because
        # one derived from the shape stays FP32 when a graph is converted to FP16.
        q = F.normalize(q.transpose(-2, -1) / 32, dim=-1, eps=1e-4)
        k = F.normalize(k.transpose(-2, -1) / 32, dim=-1, eps=1e-4)
        attn = F.softmax((q @ k.transpose(-2, -1)) * self.temp, dim=-1)
        x = (attn @ v.transpose(-2, -1)).permute(0, 3, 1, 2).reshape(b, n, c)
        return self.proj(x)


class SimplifiedAIM(nn.Module):
    def __init__(self, dim: int, reduction_ratio: int = 8) -> None:
        super().__init__()
        self.sg = nn.Sequential(nn.Conv2d(dim, 1, 1, bias=False), nn.Sigmoid())
        self.cg = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, dim // reduction_ratio, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(dim // reduction_ratio, dim, 1, bias=False),
            nn.Sigmoid(),
        )

    def forward(
        self, attn: Tensor, conv: Tensor, spatial: bool, h: int, w: int
    ) -> Tensor:
        b, n, c = attn.shape
        if spatial:
            gate = self.cg(conv.transpose(1, 2).view(b, c, h, w))
            return attn * gate.view(b, c, 1).transpose(1, 2) + conv
        gate = self.sg(attn.transpose(1, 2).view(b, c, h, w))
        return attn + conv * gate.view(b, 1, n).transpose(1, 2)


class SimplifiedFFN(nn.Module):
    def __init__(self, dim: int, expansion_ratio: float = 2.0) -> None:
        super().__init__()
        hidden = int(dim * expansion_ratio)
        self.fc1 = nn.Linear(dim, hidden, False)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim, False)
        self.smix = nn.Conv2d(hidden, hidden, 3, 1, 1, groups=hidden, bias=False)

    def forward(self, x: Tensor, h: int, w: int) -> Tensor:
        b, n, _ = x.shape
        x = self.act(self.fc1(x))
        c = x.shape[-1]
        x = self.smix(x.transpose(1, 2).view(b, c, h, w)).view(b, c, n)
        return self.fc2(x.transpose(1, 2))


class SimplifiedDATBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: int,
        ffn_ratio: float,
        aim_ratio: int,
        block_type: str,
        drop_path: float,
        shift: bool,
        local_kernel: int = 3,
    ) -> None:
        super().__init__()
        self.spatial = block_type == "spatial"
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = (
            FastSpatialWindowAttention(dim, window_size, num_heads, shift=shift)
            if self.spatial
            else FastChannelAttention(dim, num_heads)
        )
        self.conv = nn.Sequential(
            nn.Conv2d(
                dim, dim, local_kernel, 1, local_kernel // 2, groups=dim, bias=False
            ),
            nn.GELU(),
        )
        self.inter = SimplifiedAIM(dim, aim_ratio)
        self.dp = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.ffn = SimplifiedFFN(dim, ffn_ratio)

    def forward(self, x: Tensor, h: int, w: int) -> Tensor:
        b, n, c = x.shape
        y = self.n1(x)
        conv = self.conv(y.transpose(1, 2).view(b, c, h, w)).view(b, c, n)
        y = self.inter(self.attn(y, h, w), conv.transpose(1, 2), self.spatial, h, w)
        x = x + self.dp(y)
        return x + self.dp(self.ffn(self.n2(x), h, w))


class SimplifiedResidualGroup(nn.Module):
    """FDAT blocks with alternating plain and shifted windows, then a conv."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: int,
        ffn_ratio: float,
        aim_ratio: int,
        pattern: Sequence[str],
        drop_path: Sequence[float],
        local_kernel: int = 3,
    ) -> None:
        super().__init__()
        blocks = []
        n_spatial = 0
        for i, dp in enumerate(drop_path):
            kind = pattern[i % len(pattern)]
            shift = kind == "spatial" and n_spatial % 2 == 1
            n_spatial += kind == "spatial"
            blocks.append(
                SimplifiedDATBlock(
                    dim,
                    num_heads,
                    window_size,
                    ffn_ratio,
                    aim_ratio,
                    kind,
                    dp,
                    shift,
                    local_kernel,
                )
            )
        self.blocks = nn.ModuleList(blocks)
        self.conv = nn.Conv2d(dim, dim, 3, 1, 1, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        b, c, h, w = x.shape
        y = x.view(b, c, h * w).transpose(1, 2).contiguous()
        for block in self.blocks:
            y = block(y, h, w)
        return self.conv(y.transpose(1, 2).view(b, c, h, w)) + x


# --- lean blocks ----------------------------------------------------------------


class ChannelNorm(nn.LayerNorm):
    """LayerNorm over the channels of (B, C, H, W)."""

    def forward(self, input: Tensor) -> Tensor:
        return super().forward(input.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class GatedConv(nn.Module):
    """Half of the channels is filtered locally, the other half decides where it counts."""

    def __init__(self, dim: int, hidden: int, kernel: int) -> None:
        super().__init__()
        self.inp = nn.Conv2d(dim, 2 * hidden, 1)
        self.filter = nn.Conv2d(hidden, hidden, kernel, 1, kernel // 2, groups=hidden)
        self.out = nn.Conv2d(hidden, dim, 1)

    def forward(self, x: Tensor) -> Tensor:
        value, gate = self.inp(x).chunk(2, dim=1)
        return self.out(self.filter(value) * F.gelu(gate))


class LeanWindowAttention(nn.Module):
    """Window attention with narrow queries and keys. A depthwise filter on the values
    adds what is right next to a position."""

    def __init__(
        self, dim: int, window_size: int, num_heads: int, kernel: int, shift: bool
    ) -> None:
        super().__init__()
        self.ws, self.nh = window_size, num_heads
        self.shift = window_size // 2 if shift else 0
        self.key_ch = max(1, round(dim * 8 / 15 / num_heads)) * num_heads
        self.scale = (self.key_ch // num_heads) ** -0.5
        self.inp = nn.Conv2d(dim, 2 * self.key_ch + dim, 1)
        self.filter = nn.Conv2d(dim, dim, kernel, 1, kernel // 2, groups=dim)
        self.out = nn.Conv2d(dim, dim, 1)
        self.bias = nn.Parameter(torch.zeros(num_heads, window_size**2, window_size**2))

    def forward(self, x: Tensor) -> Tensor:
        b, c, h, w = x.shape
        ws, nh = self.ws, self.nh
        rows, cols = h // ws, w // ws

        def heads(t: Tensor) -> Tensor:
            return t.reshape(-1, ws * ws, nh, int(t.shape[-1]) // nh).transpose(1, 2)

        x = self.inp(x)
        local = self.filter(x[:, 2 * self.key_ch :])
        if self.shift:
            x = torch.roll(x, (-self.shift, -self.shift), dims=(2, 3))
        x = x.view(b, 2 * self.key_ch + c, rows, ws, cols, ws).permute(0, 2, 4, 3, 5, 1)
        x = x.reshape(-1, ws * ws, 2 * self.key_ch + c)
        q, k, v = x.split([self.key_ch, self.key_ch, c], dim=-1)
        attn = (heads(q) * self.scale) @ heads(k).transpose(-2, -1) + self.bias
        x = (F.softmax(attn, dim=-1) @ heads(v)).transpose(1, 2)
        x = x.reshape(b, rows, cols, ws, ws, c).permute(0, 5, 1, 3, 2, 4)
        x = x.reshape(b, c, h, w)
        if self.shift:
            x = torch.roll(x, (self.shift, self.shift), dims=(2, 3))
        return self.out(x + local)


class LeanBlock(nn.Module):
    """Window attention, a small and a large gated filter, each added to its input."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: int,
        kernel: int,
        drop_path: float,
        shift: bool,
    ) -> None:
        super().__init__()
        hidden = dim * 4 // 3
        self.steps = nn.ModuleList(
            [
                LeanWindowAttention(dim, window_size, num_heads, kernel, shift),
                GatedConv(dim, hidden, 3),
                GatedConv(dim, hidden, kernel),
            ]
        )
        self.norms = nn.ModuleList(ChannelNorm(dim) for _ in self.steps)
        self.dp = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        for norm, step in zip(self.norms, self.steps, strict=True):
            x = x + self.dp(step(norm(x)))
        return x


class LeanGroup(nn.Module):
    """Lean blocks with alternating plain and shifted windows, then a conv."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: int,
        kernel: int,
        drop_path: Sequence[float],
    ) -> None:
        super().__init__()
        self.blocks = nn.Sequential(
            *[
                LeanBlock(dim, num_heads, window_size, kernel, rate, i % 2 == 1)
                for i, rate in enumerate(drop_path)
            ]
        )
        self.conv = nn.Conv2d(dim, dim, 3, 1, 1)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.conv(self.blocks(x))


def _healthy_blocks(module: nn.Module) -> None:
    """Start values for FDAT and lean blocks: inner layers keep the size of the signal,
    layers that add to the features start at a tenth of it. With the usual small start
    (std 0.02) the blocks pass on almost nothing at first and learn much later."""
    for name, m in module.named_modules():
        if isinstance(m, nn.Conv2d | nn.Linear):
            adds = name.split(".")[-1] in ("out", "proj", "fc2", "conv")
            adds = adds or name.endswith("conv.0")
            fan = m.weight[0].numel()
            nn.init.normal_(m.weight, std=(0.1 if adds else 1.0) * fan**-0.5)
            if m.bias is not None:
                nn.init.zeros_(m.bias)


# --- temporal parts -------------------------------------------------------------


class Donor(NamedTuple):
    """A neighbour's carried state, aligned to the reading frame."""

    tokens: Tensor  # (B, state tokens, h, w)
    cues: Tensor  # (B, N_CUES, h, w)
    valid: Tensor  # (B, 1, 1, 1): 1, or 0 for "no state"
    pixels: Tensor  # (B, state channels, H, W): the same at LR size, memory last
    pixel_cues: Tensor  # (B, N_CUES, H, W)


class DonorFusion(nn.Module):
    """Lets every position pick from the states of its neighbour frames.

    A query attends to the (2r+1)^2 positions around it in every donor. All donors
    and a null key with value zero share one softmax: a position no donor explains
    gives its weight to the null key and keeps its own features. LRFlow's cues shift
    each donor's scores. Donors share all weights and carry no "past" or "future"
    label, so reversing time changes nothing.
    """

    def __init__(
        self, dim: int, donor_dim: int, num_heads: int, radius: int = 1
    ) -> None:
        super().__init__()
        if dim % num_heads:
            raise ValueError("embed_dim must be divisible by num_heads")
        self.nh, self.radius = num_heads, radius
        self.scale = (dim // num_heads) ** -0.5
        self.norm = ChannelNorm(dim)
        self.donor_norm = ChannelNorm(donor_dim)
        self.query = nn.Conv2d(dim, dim, 1, bias=False)
        self.key = nn.Conv2d(donor_dim, dim, 1, bias=False)
        self.value = nn.Conv2d(donor_dim, dim, 1, bias=False)
        self.proj = nn.Conv2d(dim, dim, 1, bias=False)
        self.cue_embed = nn.Conv2d(N_CUES, 16, 3, 1, 1)
        self.cue_bias = nn.Conv2d(16, num_heads, 1)
        # heads start from narrow to wide around the aligned position
        axis = torch.arange(-radius, radius + 1).float()
        dist = (axis[:, None] ** 2 + axis[None] ** 2).flatten()
        spread = 0.25 * 16 ** (torch.arange(num_heads) / max(num_heads - 1, 1))
        prior = -spread[:, None] * dist[None]
        self.rel_bias = nn.Parameter(prior.clone())  # (heads, K)
        self.null_key = nn.Parameter(torch.zeros(dim))
        # with content scores at zero, null gets 1/5 of the weight next to two donors
        self.null_bias = nn.Parameter(torch.log(prior.exp().sum(1) / 2))

    def forward(self, x: Tensor, donors: Sequence[Donor]) -> Tensor:
        b, c, h, w = x.shape
        nh = self.nh

        def heads(t: Tensor) -> Tensor:
            return t.reshape(b * nh, c // nh, h, w)

        q = self.query(self.norm(x)) * self.scale
        logits, values = [], []
        for donor in donors:
            tokens = self.donor_norm(donor.tokens)
            cues = F.leaky_relu(self.cue_embed(donor.cues), 0.2)
            bias = self.cue_bias(cues)
            # Not added to bias: TensorRT 11.5 can't build a convolution followed by an
            # addition of one number per batch entry.
            closed = ((donor.valid - 1) * 1e4).expand(b, nh, 1, 1)
            closed = closed.reshape(b * nh, 1, 1, 1)
            for i, key in enumerate(_shifts(self.key(tokens), self.radius)):
                score = heads(q * key).sum(dim=1, keepdim=True) + closed
                rel = self.rel_bias[:, i].view(1, nh, 1, 1)
                logits.append(score + (bias + rel).reshape(b * nh, 1, h, w))
            values += _shifts(self.value(tokens), self.radius)
        null = heads(q * self.null_key.view(1, c, 1, 1)).sum(dim=1, keepdim=True)
        null_bias = self.null_bias.view(1, nh, 1, 1).expand(b, nh, h, w)
        logits.append(null + null_bias.reshape(b * nh, 1, h, w))

        weight = F.softmax(torch.cat(logits, dim=1), dim=1)
        out = weight[:, :1] * heads(values[0])
        for i, value in enumerate(values[1:], 1):
            out = out + weight[:, i : i + 1] * heads(value)
        return x + self.proj(out.reshape(b, c, h, w))


def _healthy_init(module: nn.Module) -> None:
    """The network's usual small start (std 0.02) leaves narrow full-size layers almost
    without signal for hundreds of steps."""
    for m in module.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, a=0.2)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
    for m in module.modules():
        if isinstance(m, _HRResBlock):
            with torch.no_grad():
                m.body[-1].weight.mul_(0.1)  # type: ignore[union-attr,operator]


class _HRResBlock(nn.Module):
    def __init__(self, ch: int, dilation: int = 1) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(ch, ch, 3, 1, dilation, dilation=dilation),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ch, ch, 3, 1, 1),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.body(x)


class PixelMemory(nn.Module):
    """Picture-like channels that travel from frame to frame at LR size.

    Per pixel, a gate mixes what arrives with what the current frame shows. Nothing
    encodes them again on the way, so a detail that only one frame shows clearly is
    still there several frames later.
    """

    def __init__(self, in_ch: int, ch: int) -> None:
        super().__init__()
        self.ch = ch
        self.encode = nn.Conv2d(in_ch, ch, 3, 1, 1)
        self.gate = nn.Sequential(
            nn.Conv2d(2 * ch + 1 + N_CUES, 16, 3, 1, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(16, ch, 3, 1, 1),
            nn.Sigmoid(),
        )

    def init_weights(self) -> None:
        _healthy_init(self)
        with torch.no_grad():  # the first channels start as the picture itself
            for i in range(min(self.ch, self.encode.in_channels)):
                self.encode.weight[i].zero_()
                self.encode.weight[i, i, 1, 1] = 1
        nn.init.zeros_(self.gate[-2].weight)  # type: ignore[arg-type]

    def forward(self, new: Tensor, donor: Donor | None) -> Tensor:
        """``new``: the current frame through ``encode``."""
        if donor is None:
            return new
        old = donor.pixels[:, -self.ch :]
        change = old - new
        # |change| from the ops the rest of the graph uses, known to run on DirectML
        size = torch.maximum(old, new) - torch.minimum(old, new)
        size = size.sum(dim=1, keepdim=True) * (1 / self.ch)
        keep = self.gate(torch.cat([old, new, size, donor.pixel_cues], dim=1))
        return new + keep * (donor.valid * MEMORY_KEEP) * change


class PropagationCell(nn.Module):
    """One recurrent step: read the aligned neighbour state, process, write a state.

    The new state is a projection of normalised features, so its size is bounded by
    the weights and can't grow over a long stream. It is stored at LR resolution
    (pixel-shuffled), because warping unshuffled features can't express a motion
    smaller than one unshuffle block. Behind it follow the pixel memory's channels. The
    last channel is 1: an all-zero state therefore means "no state", which is how
    streams start and reset.
    """

    def __init__(
        self,
        dim: int,
        state_ch: int,
        unshuffle: int,
        body: nn.Module,
        num_heads: int,
        memory: PixelMemory | None,
    ) -> None:
        super().__init__()
        self.unshuffle = unshuffle
        tokens = state_ch * unshuffle**2
        self.fuse = DonorFusion(dim, tokens, num_heads)
        self.body = body
        self.norm = ChannelNorm(dim)
        self.to_state = nn.Conv2d(dim, tokens, 1)
        self.memory = memory

    def forward(self, x: Tensor, seen: Tensor | None, donor: Donor | None) -> Tensor:
        """``seen``: the frame as ``PixelMemory.encode`` returns it, if there is one."""
        if donor is not None:
            x = self.fuse(x, [donor])
        h = self.to_state(self.norm(self.body(x)))
        if self.unshuffle > 1:
            h = F.pixel_shuffle(h, self.unshuffle)
        parts = [h]
        if self.memory is not None and seen is not None:
            parts.append(_like(self.memory(seen, donor), h))
        return torch.cat([*parts, torch.ones_like(h[:, :1])], dim=1)


class DetailStage(nn.Module):
    """Adds small details at LR size, where neighbours line up pixel by pixel.

    It compares the frame and the trunk's picture with what every neighbour brings: its
    moved frame, state and pixel memory. All neighbours share weights and are added up,
    so their order and number are free. Starts as "no change".
    """

    def __init__(
        self, frame_ch: int, picture_ch: int, state_ch: int, ch: int, blocks: int = 1
    ) -> None:
        super().__init__()
        self.frame_ch = frame_ch
        seen = frame_ch + picture_ch
        self.own = nn.Conv2d(seen, ch, 3, 1, 1)
        self.near = nn.Conv2d(seen + state_ch + frame_ch + N_CUES, ch, 3, 1, 1)
        self.body = nn.Sequential(
            nn.LeakyReLU(0.2, inplace=True),
            *[_HRResBlock(ch) for _ in range(blocks)],
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ch, picture_ch, 3, 1, 1),
        )

    def init_weights(self) -> None:
        _healthy_init(self)
        nn.init.zeros_(self.body[-1].weight)  # type: ignore[arg-type]

    def forward(
        self, frame: Tensor, picture: Tensor, donors: Sequence[tuple[Donor, Tensor]]
    ) -> Tensor:
        """``donors``: each with the neighbouring frame, moved onto this one."""
        seen = torch.cat([frame, picture], dim=1)
        x = self.own(seen)
        for donor, moved in donors:
            brought = [seen, donor.pixels, moved - frame, donor.pixel_cues]
            x = x + F.leaky_relu(self.near(torch.cat(brought, 1)), 0.2) * donor.valid
        return self.body(x)


class FullSizePath(nn.Module):
    """Layers at full and half size around the trunk, so that small details don't have
    to pass through its blocks of up to 4x4 pixels.

    On the way in, the frame shrinks step by step to the trunk's size (at 3x and more
    the trunk works at LR size already, so there is nothing to shrink). On the way out,
    every size gets its features from the way in back. At LR size, where neighbours
    line up pixel by pixel, each neighbour adds what it brings: its moved frame, state
    and pixel memory. All neighbours share weights and are added up, so their order and
    number are free. Starts as "no change", and without the neighbours.
    """

    def __init__(
        self,
        frame_ch: int,
        picture_ch: int,
        dim: int,
        state_ch: int,
        widths: Sequence[int],
        ups: Sequence[int],
        n_down: int,
        blocks: int,
    ) -> None:
        """``ups``: the steps from the trunk's size to HR, with the ``widths`` behind
        them. ``n_down``: how many of them lead to LR size."""
        super().__init__()
        self.n_down = n_down
        inward = [*reversed(widths[:n_down]), dim]  # from LR size to the trunk's
        self.down = nn.ModuleList()
        for i in range(n_down):
            first = (
                [nn.Conv2d(frame_ch, inward[0], 3, 1, 1)]
                if i == 0
                else [nn.LeakyReLU(0.2), nn.Conv2d(inward[i - 1], inward[i], 3, 2, 1)]
            )
            self.down.append(nn.Sequential(*first, _HRResBlock(inward[i])))
        self.to_tokens = (
            nn.Sequential(nn.LeakyReLU(0.2), nn.Conv2d(inward[-2], dim, 3, 2, 1))
            if n_down
            else None
        )
        lr_ch = widths[n_down - 1] if n_down else dim
        self.near = nn.Conv2d(2 * frame_ch + lr_ch + state_ch + N_CUES, lr_ch, 3, 1, 1)
        self.up = nn.ModuleList()
        for i, (step, width) in enumerate(zip(ups, widths, strict=True)):
            before = widths[i - 1] if i else dim
            refine = (
                [nn.LeakyReLU(0.2), _HRResBlock(before), nn.LeakyReLU(0.2)] if i else []
            )
            grow = [nn.Conv2d(before, width * step**2, 1), nn.PixelShuffle(step)]
            self.up.append(nn.Sequential(*refine, *grow))
        self.to_picture = nn.Sequential(
            nn.LeakyReLU(0.2),
            *[_HRResBlock(widths[-1], 2 if i else 1) for i in range(blocks)],
            nn.LeakyReLU(0.2),
            nn.Conv2d(widths[-1], picture_ch, 3, 1, 1),
        )

    def init_weights(self) -> None:
        _healthy_init(self)
        nn.init.zeros_(self.near.weight)
        nn.init.zeros_(self.to_picture[-1].weight)  # type: ignore[arg-type]

    def encode(self, frame: Tensor) -> tuple[Tensor | None, list[Tensor]]:
        """The frame's tokens for the trunk, and its features for ``decode``."""
        kept = []
        x = frame
        for down in self.down:
            x = down(x)
            kept.append(x)
        return None if self.to_tokens is None else self.to_tokens(x), kept[::-1]

    def _add_neighbours(
        self, x: Tensor, frame: Tensor, donors: Sequence[tuple[Donor, Tensor]]
    ) -> Tensor:
        out = x
        for donor, moved in donors:
            brought = [frame, x, donor.pixels, moved - frame, donor.pixel_cues]
            near = F.leaky_relu(self.near(torch.cat(brought, dim=1)), 0.2)
            out = out + near * donor.valid
        return out

    def decode(
        self,
        x: Tensor,
        frame: Tensor,
        kept: Sequence[Tensor],
        donors: Sequence[tuple[Donor, Tensor]],
    ) -> Tensor:
        """``donors``: each with the neighbouring frame, moved onto this one."""
        if not self.n_down:
            x = self._add_neighbours(x, frame, donors)
        for i, up in enumerate(self.up):
            x = up(x)
            if i < self.n_down:
                x = x + kept[i]
            if i == self.n_down - 1:
                x = self._add_neighbours(x, frame, donors)
        return self.to_picture(x)


@dataclass
class RecurrentState:
    """What a stream carries from one call to the next."""

    h: Tensor  # (B, state_ch + 1, H, W): the past chain's state of ``x_prev``
    x_prev: Tensor  # (B, 3, H, W): the padded frame it belongs to

    def detach(self) -> RecurrentState:
        return RecurrentState(self.h.detach(), self.x_prev.detach())


# --- network --------------------------------------------------------------------


class TFDATv3(nn.Module):
    """Recurrent TFDAT. See the module docstring for the data flow.

    ``output`` chooses what ``forward`` returns by default:

    - ``"center"``: (B, T, 3, H, W) -> (B, 3, sH, sW), the centre frame of an odd
      window, like TFDATv2. Trains on the same paired clips (HR for the centre frame
      only) and exports to a one-input, one-output ONNX.
    - ``"sequence"``: (B, T, 3, H, W) -> (B, T - lookahead, 3, sH, sW), with a carried
      ``RecurrentState``. Needs HR for every output frame.

    The weights are the same, so a model trained one way runs the other way.

    ``encoder_groups`` moves that many of the ``num_groups`` trunk groups in front of
    the recurrence. Every frame then arrives cleaner at the cell and the fusion, but a
    window pays for them on all of its frames. ``train_lookahead`` ([least, most]) and
    ``grad_frames`` make window training resemble a stream, see ``_stream_like``.

    ``memory_ch`` channels of the state are a ``PixelMemory`` (0 leaves it out).
    ``detail_ch`` and ``mid_dim`` are the widths of the layers at HR and at half that
    size, ``hr_refine_blocks`` how many residual blocks follow at HR size, and
    ``local_kernel`` the size of the blocks' large depthwise filters.

    ``blocks: "fdat"`` with ``full_size_path: false`` is TFDATv2's trunk, for training
    on from a TFDATv2 checkpoint. ``detail_ch`` is then the width of the
    ``DetailStage`` (0 leaves it out).
    """

    def __init__(
        self,
        num_in_ch: int = 3,
        num_out_ch: int = 3,
        scale: int = 2,
        clip_size: int = 5,
        output: str = "center",
        lookahead: int = 2,
        embed_dim: int = 120,
        blocks: str = "lean",
        full_size_path: bool = True,
        num_groups: int = 4,
        depth_per_group: int | None = None,
        encoder_groups: int = 0,
        prop_depth: int = 1,
        state_ch: int | None = None,
        memory_ch: int = 8,
        detail_ch: int = 32,
        num_heads: int = 4,
        window_size: int = 8,
        local_kernel: int = 7,
        ffn_expansion_ratio: float = 2.0,
        aim_reduction_ratio: int = 8,
        group_block_pattern: list[str] | None = None,
        drop_path_rate: float = 0.0,
        mid_dim: int = 64,
        upsampler_type: SampleMods3 = "pixelshuffle",
        hr_refine_blocks: int = 1,
        train_lookahead: Sequence[int] | None = None,
        grad_frames: int = 4,
        train_flow: bool = True,
        flow_aux_weight: float = 0.1,
        flow_aux_smooth_weight: float = 0.1,
        flow_aux_anneal_iters: int = 100000,
        flow_sup_weight: float = 0.1,
    ) -> None:
        super().__init__()
        if clip_size % 2 == 0:
            raise ValueError("clip_size must be odd")
        if output not in ("center", "sequence"):
            raise ValueError(f"output must be 'center' or 'sequence', got {output!r}")
        if lookahead < 0:
            raise ValueError(f"lookahead must be >= 0, got {lookahead}")
        if not 0 <= encoder_groups < num_groups:
            raise ValueError("encoder_groups must be at least 0 and below num_groups")
        if train_lookahead is not None and not (
            len(train_lookahead) == 2
            and 0 <= train_lookahead[0] <= train_lookahead[1] <= clip_size // 2
        ):
            raise ValueError(
                "train_lookahead must be [least, most], with most <= clip_size // 2"
            )
        if grad_frames < 1:
            raise ValueError("grad_frames must be at least 1")
        if local_kernel % 2 == 0:
            raise ValueError("local_kernel must be odd")
        if blocks not in ("lean", "fdat"):
            raise ValueError(f"blocks must be 'lean' or 'fdat', got {blocks!r}")
        if (memory_ch or full_size_path) and not detail_ch:
            raise ValueError(
                "detail_ch must be above 0 with memory_ch, which it reads, and with"
                " full_size_path"
            )
        if full_size_path and upsampler_type != "pixelshuffle":
            raise ValueError("full_size_path needs upsampler_type 'pixelshuffle'")
        self.encoder_groups = encoder_groups
        self.train_lookahead = tuple(train_lookahead) if train_lookahead else None
        self.grad_frames = grad_frames
        pattern = group_block_pattern or ["spatial", "channel"]
        self.clip_size = clip_size
        self.output = output
        self.lookahead = lookahead
        self.upscale = scale
        self.num_in_ch = num_in_ch
        self.res_connect = num_in_ch == num_out_ch

        # 1x and 2x run the trunk at 1/4 and 1/2 of the LR size
        self.unshuffle = 4 // scale if scale <= 2 else 1
        u = self.unshuffle
        if state_ch is None:
            # at least embed_dim values per trunk token
            state_ch = max(16, math.ceil(embed_dim / u**2 / 8) * 8)
        self.token_ch = state_ch
        self.state_ch = state_ch + memory_ch  # carried channels without the last one

        self.conv_first = nn.Sequential(
            nn.Conv2d(num_in_ch * u**2, embed_dim, 3, 1, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(embed_dim, embed_dim, 3, 1, 1),
        )

        def group(drop_path: Sequence[float]) -> nn.Module:
            if blocks == "lean":
                return LeanGroup(
                    embed_dim, num_heads, window_size, local_kernel, drop_path
                )
            return SimplifiedResidualGroup(
                embed_dim,
                num_heads,
                window_size,
                ffn_expansion_ratio,
                aim_reduction_ratio,
                pattern,
                drop_path,
                local_kernel,
            )

        # one unit of depth: a lean block, or one FDAT block of every kind in the pattern
        per_depth = 1 if blocks == "lean" else len(pattern)
        if depth_per_group is None:
            depth_per_group = 4 if blocks == "lean" else 3

        # drop path stays out of the recurrence: its noise would build up over time
        self.cell = PropagationCell(
            embed_dim,
            state_ch,
            u,
            group([0.0] * prop_depth * per_depth),
            num_heads,
            PixelMemory(num_in_ch, memory_ch) if memory_ch else None,
        )
        self.fuse = DonorFusion(embed_dim, state_ch * u**2, num_heads)

        depth = depth_per_group * per_depth
        rates = torch.linspace(0, drop_path_rate, num_groups * depth).tolist()
        self.groups = nn.Sequential(
            *[group(rates[i * depth : (i + 1) * depth]) for i in range(num_groups)]
        )
        self.conv_after = nn.Conv2d(embed_dim, embed_dim, 3, 1, 1, bias=False)
        self.full_size: FullSizePath | None = None
        self.detail: DetailStage | None = None
        self.upsampler: nn.Module | None = None
        self.hr_refine: nn.Sequential | None = None
        if full_size_path:
            steps = {3: [3], 8: [2, 2, 2]}.get(scale, [2, 2])
            self.full_size = FullSizePath(
                num_in_ch,
                num_out_ch,
                embed_dim,
                self.state_ch,
                [mid_dim] * (len(steps) - 1) + [detail_ch],
                steps,
                int(math.log2(u)),
                hr_refine_blocks,
            )
        else:
            self.upsampler = UniUpsampleV3(
                upsampler_type,
                4 if scale <= 2 else scale,
                embed_dim,
                num_out_ch,
                mid_dim,
                4,
            )
            self.hr_refine = nn.Sequential(
                nn.Conv2d(num_out_ch, 32, 3, 1, 1),
                nn.LeakyReLU(0.2, inplace=True),
                *[_HRResBlock(32, 2 if i else 1) for i in range(hr_refine_blocks)],
                nn.Conv2d(32, num_out_ch, 3, 1, 1),
            )
            if detail_ch:
                self.detail = DetailStage(
                    num_in_ch, num_out_ch * scale**2, self.state_ch, detail_ch
                )
        self.apply(self._init_weights)
        for module in (self.conv_first, self.conv_after, self.hr_refine):
            if module is not None:
                _healthy_init(module)
        if self.upsampler is not None and upsampler_type == "pixelshuffle":
            _healthy_init(self.upsampler)
            last = [m for m in self.upsampler.modules() if isinstance(m, nn.Conv2d)][-1]
            nn.init.zeros_(last.weight)
        for module in (self.groups, self.cell.body):
            _healthy_blocks(module)
        for module in (self.cell.memory, self.detail, self.full_size):
            if module is not None:
                module.init_weights()
        nn.init.zeros_(self.fuse.proj.weight)  # starts as the single-frame network
        for fusion in (self.fuse, self.cell.fuse):
            nn.init.zeros_(fusion.cue_bias.weight)
        if self.hr_refine is not None:
            nn.init.zeros_(self.hr_refine[-1].weight)  # type: ignore[arg-type]
        # after apply(): LRFlow has its own init
        self.flow_net = LRFlow(num_in_ch)

        self.align = math.lcm(u * window_size, FLOW_STRIDE * 4)

        self.train_flow = train_flow
        if not train_flow:
            self.flow_net.requires_grad_(False)
            flow_aux_weight = 0.0
        self.flow_aux_weight = flow_aux_weight
        self.flow_aux_smooth_weight = flow_aux_smooth_weight
        self.flow_aux_anneal_iters = flow_aux_anneal_iters
        self.flow_sup_weight = flow_sup_weight if train_flow else 0.0
        self.flow_aux_loss: Tensor | None = None
        self.flow_sup_loss: Tensor | None = None
        self.register_buffer(
            "_flow_aux_weight_buf", torch.tensor(flow_aux_weight), persistent=False
        )
        self._flow_aux_weight_buf: Tensor
        self._flow_aux_ended = flow_aux_weight <= 0
        self._iter_synced = False

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear | nn.Conv2d):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    @property
    def is_recurrent(self) -> bool:
        """Read by trainers that unroll sequences with a carried state."""
        return self.output == "sequence"

    # -- loading and auxiliary losses

    def map_state_dict(self, state_dict: StateDict) -> StateDict:
        """Keep what a TFDATv2 checkpoint shares with this network (stem, trunk,
        upsampler, HR tail). Load it with ``strict_load_g: false``."""
        own = self.state_dict()
        state_dict = self._more_refine_blocks(state_dict, own)
        state_dict = self._wider_filters(state_dict, own)
        if "temporal_fusion.emb_center.weight" not in state_dict:
            return state_dict
        return {
            k: v
            for k, v in state_dict.items()
            if k in own and not k.startswith("flow_net.") and v.shape == own[k].shape
        }

    @staticmethod
    def _more_refine_blocks(state_dict: StateDict, own: StateDict) -> StateDict:
        """``state_dict`` with as many ``hr_refine_blocks`` as this network has. The last
        convolution comes after the blocks, so its number depends on theirs. Blocks the
        checkpoint doesn't have start as "no change"."""

        def last_conv(state: StateDict) -> int:
            names = [k.split(".") for k in state if k.startswith("hr_refine.")]
            return max((int(n[1]) for n in names if n[2] == "weight"), default=0)

        old, new = last_conv(state_dict), last_conv(own)
        if not 0 < old < new:
            return state_dict
        out = dict(state_dict)
        for kind in ("weight", "bias"):
            out[f"hr_refine.{new}.{kind}"] = out.pop(f"hr_refine.{old}.{kind}")
            for block in range(old, new):
                name = f"hr_refine.{block}.body.2.{kind}"
                out[name] = torch.zeros_like(own[name])
        return out

    @staticmethod
    def _wider_filters(state_dict: StateDict, own: StateDict) -> StateDict:
        """``state_dict`` with the blocks' smaller ``local_kernel`` filters padded with
        zeros, which gives the same result."""
        out = dict(state_dict)
        for name, weight in state_dict.items():
            if name.endswith(".conv.0.weight") and ".blocks." in name and name in own:
                pad = (own[name].shape[-1] - weight.shape[-1]) // 2
                if pad > 0:
                    out[name] = F.pad(weight, (pad, pad, pad, pad))
        return out

    def set_current_iter(self, current_iter: int) -> None:
        """Update the annealed flow loss weight, outside CUDA graph capture."""
        self._iter_synced = True
        weight = self._aux_weight(current_iter)
        self._flow_aux_ended = weight <= 0.0
        self._flow_aux_weight_buf.fill_(weight)

    def _aux_weight(self, current_iter: int | None) -> float:
        if current_iter is None or self.flow_aux_anneal_iters <= 0:
            return self.flow_aux_weight
        ramp = max(0.0, 1.0 - current_iter / self.flow_aux_anneal_iters)
        return self.flow_aux_weight * ramp

    @property
    def aux_loss_state(self) -> bool:
        """Whether the next training forward computes the photometric flow loss
        (SRModel records its CUDA graph again when this changes)."""
        return self.flow_aux_weight > 0 and not self._flow_aux_ended

    def get_aux_losses(self, current_iter: int | None = None) -> dict[str, Tensor]:
        """Flow losses of the last training forward."""
        losses: dict[str, Tensor] = {}
        if self.flow_sup_loss is not None:
            losses["l_g_flow_sup"] = self.flow_sup_loss * self.flow_sup_weight
        if self.flow_aux_loss is None:
            return losses
        if current_iter is None or self._iter_synced:
            if not self._flow_aux_ended:
                losses["l_g_flow_aux"] = self.flow_aux_loss * self._flow_aux_weight_buf
        else:
            weight = self._aux_weight(current_iter)
            self._flow_aux_ended = weight <= 0.0
            if weight > 0:
                losses["l_g_flow_aux"] = self.flow_aux_loss * weight
        return losses

    def __deepcopy__(self, memo: dict[int, Any]) -> TFDATv3:
        # the losses of the last forward are non-leaf tensors, which can't be copied
        saved = self.flow_aux_loss, self.flow_sup_loss
        self.flow_aux_loss = self.flow_sup_loss = None
        try:
            result = self.__class__.__new__(self.__class__)
            memo[id(self)] = result
            for k, v in self.__dict__.items():
                setattr(result, k, copy.deepcopy(v, memo))
            return result
        finally:
            self.flow_aux_loss, self.flow_sup_loss = saved

    def _flow_losses(
        self,
        frames: Tensor,
        flow: Flow,
        source: list[int],
        target: list[int],
        live: Tensor | None,
        exact: Tensor | None,
    ) -> None:
        """Losses on the flows of all (source, target) frame pairs, (B*E, ...).

        ``live`` (B, E) leaves out pairs across a cut. ``exact`` (B, T, 3, H, W) is
        the true flow from each frame to the previous one on synthetic motion
        (x, y, valid).
        """
        total = flow.total()
        if self.aux_loss_state:
            src, tgt = (_merge_time(frames[:, i]) for i in (source, target))
            keep = None if live is None else live.reshape(-1, 1, 1, 1).to(total.dtype)
            error = (warp(src, flow) - tgt).abs()
            if keep is None:
                photo, smooth = error.mean(), flow_smoothness(total, tgt)
            else:
                share = keep.mean().clamp_min(1e-6)
                photo = (error * keep).mean() / share
                smooth = flow_smoothness(total * keep, tgt) / share
            self.flow_aux_loss = photo + self.flow_aux_smooth_weight * smooth
        if exact is not None and self.flow_sup_weight > 0:
            past = [
                e for e, (s, t) in enumerate(zip(source, target, strict=True)) if s < t
            ]
            pred = _split_time(total, len(source))[:, past].float()
            true = exact[:, [target[e] for e in past]].float()
            valid = true[:, :, 2:]
            if live is not None:
                valid = valid * live[:, past, None, None, None].to(valid.dtype)
            epe = ((pred - true[:, :, :2]).square().sum(2, keepdim=True) + 1e-6).sqrt()
            self.flow_sup_loss = (epe * valid).sum() / valid.sum().clamp_min(1.0)

    # -- the network

    def _donor(
        self,
        parts: int,
        state: Tensor,
        flow: Sequence[Tensor],
        frame: Tensor | None = None,
    ) -> tuple[Donor, Tensor]:
        """A neighbour's state, and its ``frame`` if given, moved onto this frame.

        ``parts``: how many frames' states the batch holds, (parts*B, ...).
        """
        parts = 1 if self.training else parts
        base, res, cues = flow
        carried = state[:, :-1]
        if frame is not None:  # in one go: a lookup costs little more for more channels
            carried = torch.cat([carried, _like(frame, state)], dim=1)
        moved = warp_sharp(carried, Flow(base, res), parts)
        pixels = moved[:, : self.state_ch]
        tokens = _unshuffle(moved[:, : self.token_ch], self.unshuffle)
        pixel_cues = _up_nearest(cues, FLOW_STRIDE)
        scale = FLOW_STRIDE // self.unshuffle
        if scale > 1:
            cues = F.interpolate(
                cues, scale_factor=float(scale), mode="bilinear", align_corners=False
            )
        # The last channel is all 1, or all 0 without a state. amax: DirectML can't
        # compile a graph that slices one pixel out, and a mean could overflow in bf16.
        valid = state[:, -1:].amax((2, 3), keepdim=True)
        donor = Donor(tokens, cues, valid, pixels, pixel_cues)
        return donor, moved[:, self.state_ch :]

    def _cell(
        self,
        x: Tensor,
        seen: Tensor | None,
        parts: int,
        state: Tensor | None,
        *flow: Tensor,
    ) -> Tensor:
        donor = None if state is None else self._donor(parts, state, flow)[0]
        return self.cell(x, seen, donor)

    def _reconstruct(
        self, x: Tensor, frame: Tensor, donors: Sequence[tuple[Donor, Tensor]] = ()
    ) -> Tensor:
        trunk = self.groups[self.encoder_groups :]
        if self.full_size is not None:
            tokens, kept = self.full_size.encode(frame)
            x = x if tokens is None else x + tokens
            x = self.conv_after(trunk(x)) + x
            out = self.full_size.decode(x, frame, kept, donors)
        else:
            assert self.upsampler is not None
            out = self.upsampler(self.conv_after(trunk(x)) + x)
        if self.res_connect:
            base = frame
            if self.upscale > 1:
                base = F.interpolate(
                    frame,
                    scale_factor=float(self.upscale),
                    mode="bilinear",
                    align_corners=False,
                )
            out = out + base
        if self.detail is not None:
            more = self.detail(frame, _unshuffle(out, self.upscale), donors)
            if self.upscale > 1:
                more = F.pixel_shuffle(more, self.upscale)
            out = out + more
        return out if self.hr_refine is None else out + self.hr_refine(out)

    def _run(
        self,
        x: Tensor,
        first: int,
        n_out: int,
        h0: Tensor | None = None,
        need_state: bool = False,
        reset: Tensor | None = None,
        cut: Tensor | None = None,
        exact_flow: Tensor | None = None,
        use_checkpoint: bool = False,
        reconstruct: bool = True,
    ) -> tuple[Tensor, Tensor | None]:
        """Restore frames ``first`` to ``first + n_out - 1`` of padded ``x`` (B, T, ...).

        With ``h0``, frame 0 is the frame that state belongs to; it only serves as
        the source of the first warp. Returns the outputs, frame by frame along the
        batch (n_out*B, ...), and, with ``need_state``, the past chain's state of the
        last output frame. ``reconstruct=False`` only advances the state: the outputs
        stay empty and there are no flow losses.
        """
        # int(): the frame count is structure, not a value an ONNX trace may carry
        # along. The batch size is one: nothing below may turn it into a number.
        t_all = int(x.shape[1])
        empty_shape = (x.shape[0], self.state_ch + 1, *x.shape[-2:])
        last = first + n_out - 1
        anchor = h0 is not None

        def call(fn: Any, *args: Any) -> Any:
            if use_checkpoint and torch.is_grad_enabled():
                return checkpoint(fn, *args, use_reentrant=False)
            return fn(*args)

        # Everything that doesn't depend on a state runs batched over frames.
        skip = 1 if anchor else 0
        images = _unshuffle(_merge_time(x[:, skip:]), self.unshuffle)
        feats = self.conv_first(images)
        if self.encoder_groups:
            feats = call(self.groups[: self.encoder_groups], feats)
        feats = _split_time(feats, t_all - skip)
        seen: Tensor | None = None
        if self.cell.memory is not None:
            pixels = self.cell.memory.encode(_merge_time(x[:, skip:]))
            seen = _split_time(pixels, t_all - skip)

        def feat(t: int) -> Tensor:
            return feats[:, t - skip]

        past = list(range(1, last + 1))  # t: flow from t - 1
        future = list(range(first, t_all - 1))  # t: flow from t + 1
        source = [t - 1 for t in past] + [t + 1 for t in future]
        target = past + future
        edge = {(s, t): e for e, (s, t) in enumerate(zip(source, target, strict=True))}
        flows: list[Tensor] = []  # (E, B, ...)
        if edge:
            pyramid = [
                _split_time(f, t_all).transpose(0, 1)
                for f in self.flow_net.encode(_merge_time(x))
            ]
            found = self.flow_net.estimate(
                [_merge_time(f[source]) for f in pyramid],
                [_merge_time(f[target]) for f in pyramid],
                pairs=len(source),
            )
            flows = [_split_parts(f, len(source)) for f in (*found.flow, found.cues)]
            if self.training and self.train_flow and reconstruct:
                closed = torch.zeros(
                    (x.shape[0], t_all), dtype=torch.bool, device=x.device
                )
                for mask in (reset, cut):
                    closed = closed if mask is None else closed | mask.bool()
                later = [max(s, t) for s, t in zip(source, target, strict=True)]
                self._flow_losses(
                    x,
                    Flow(*(_merge_time(f.transpose(0, 1)) for f in flows[:2])),
                    source,
                    target,
                    None if reset is None and cut is None else ~closed[:, later],
                    exact_flow,
                )

        def arriving(state: Tensor | None, s: int, t: int) -> Tensor | None:
            """The state of frame ``s`` as frame ``t`` sees it: empty across a reset."""
            if state is None or reset is None:
                return state
            keep = ~reset[:, max(s, t)].bool()
            return state * keep.view(-1, 1, 1, 1).to(state.dtype)

        # The two chains share weights, so they advance together as one batch.
        h: dict[int, Tensor | None] = {0: h0} if anchor else {}
        ahead: dict[int, Tensor | None] = {}
        chain_h = [(t, t - 1, h) for t in range(skip, last + 1 if need_state else last)]
        chain_b = [(t, t + 1, ahead) for t in range(t_all - 1, first, -1)]
        for i in range(max(len(chain_h), len(chain_b))):
            steps = [c[i] for c in (chain_h, chain_b) if i < len(c)]
            states = [arriving(store.get(s), s, t) for t, s, store in steps]
            inputs = torch.cat([feat(t) for t, _, _ in steps])
            shown = None
            if seen is not None:
                shown = torch.cat([seen[:, t - skip] for t, _, _ in steps])
            if all(state is None for state in states):
                new = call(self._cell, inputs, shown, len(steps), None)
            else:
                none = any(state is None for state in states)
                empty = x.new_zeros(empty_shape) if none else None
                donors = torch.cat([empty if s is None else s for s in states])  # type: ignore[misc]
                # a chain's first frame has no flow; any will do for an empty state
                edges = [edge.get((s, t), 0) for t, s, _ in steps]
                flow = [torch.cat([f[e] for e in edges]) for f in flows]
                new = call(self._cell, inputs, shown, len(steps), donors, *flow)
            advanced = _split_parts(new, len(steps)) if len(steps) > 1 else [new]
            for i_step, (t, _, store) in enumerate(steps):
                store[t] = advanced[i_step]

        if not reconstruct:
            return x.new_zeros(0), h.get(last)

        # Fuse and reconstruct all output frames as one batch.
        frames = range(first, last + 1)
        fused = torch.cat([feat(t) for t in frames])
        donors = []
        for step, store in ((-1, h), (1, ahead)):
            states = [arriving(store.get(t + step), t + step, t) for t in frames]
            if all(state is None for state in states):
                continue
            states = [x.new_zeros(empty_shape) if s is None else s for s in states]
            edges = [edge.get((t + step, t), 0) for t in frames]
            flow = [torch.cat([f[e] for e in edges]) for f in flows]
            near = None
            if self.detail is not None or self.full_size is not None:
                # a neighbour outside the clip has no state, so its picture won't count
                there = [t + step if 0 <= t + step < t_all else t for t in frames]
                near = torch.cat([x[:, s] for s in there])
            donors.append(self._donor(n_out, torch.cat(states), flow, near))
        if donors:
            fused = self.fuse(fused, [donor for donor, _ in donors])
        centre = torch.cat([x[:, t] for t in frames])
        out = call(self._reconstruct, fused, centre, donors)
        return out, h.get(last) if need_state else None

    def pad(self, x: Tensor) -> Tensor:
        """Replicate the right and bottom border of (B, T, 3, H, W) up to ``align``."""
        b, t, c, h, w = x.shape
        ph, pw = -h % self.align, -w % self.align
        if ph or pw:
            x = F.pad(x.reshape(b * t, c, h, w), (0, pw, 0, ph), mode="replicate")
            x = x.view(b, t, c, h + ph, w + pw)
        return x

    def _crop(self, out: Tensor, h: int, w: int) -> Tensor:
        h, w = h * self.upscale, w * self.upscale
        # no Slice when nothing is cropped: it hides the output's channel count from
        # ONNX readers when height and width are dynamic
        if out.shape[-2] == h and out.shape[-1] == w:
            return out
        return out[..., :h, :w]

    def forward_center(self, x: Tensor) -> Tensor:
        """The restored centre frame of (B, T, 3, H, W), T odd."""
        h, w = x.shape[-2:]
        mid = int(x.shape[1]) // 2
        x = self.pad(x)
        if self.training and self.train_lookahead is not None:
            out = self._stream_like(x, mid, *self.train_lookahead)
        else:
            out, _ = self._run(x, mid, 1)
        return self._crop(out, h, w)

    def _stream_like(self, x: Tensor, mid: int, least: int, most: int) -> Tensor:
        """Restore frame ``mid`` the way a stream would: with a long past, and a
        look-ahead of ``least`` to ``most`` frames, drawn for every sample.

        A plain window always sees as far ahead as back, and never a state more than
        half a window old. Only the last ``grad_frames`` past frames get gradients.
        """
        b = x.shape[0]
        x = x[:, : mid + most + 1]
        # A scene that starts right behind the look-ahead hides the frames after it.
        # The sizes stay the same, so this works in a recorded CUDA graph too.
        ahead = torch.randint(least, most + 1, (b, 1), device=x.device)
        reset = torch.arange(x.shape[1], device=x.device)[None] == mid + ahead + 1
        start = mid - self.grad_frames
        state = None
        if start > 0:
            with torch.no_grad():
                _, state = self._run(
                    x[:, :start], start - 1, 1, need_state=True, reconstruct=False
                )
            x, reset, mid = x[:, start - 1 :], reset[:, start - 1 :], mid - start + 1
        return self._run(x, mid, 1, h0=state, reset=reset)[0]

    def forward_stream(
        self, frames: Tensor, h: Tensor, lookahead: int
    ) -> tuple[Tensor, Tensor]:
        """One call of a stream, without padding (the ONNX export target).

        ``frames`` (B, 1 + N + lookahead, 3, H, W): the last frame of the previous
        call, N frames to restore, and the frames after them. ``h`` is the state the
        previous call returned; all zeros starts a stream (the first frame is then
        ignored). Returns the N restored frames and the new state.
        """
        n_out = int(frames.shape[1]) - 1 - lookahead
        out, state = self._run(frames, 1, n_out, h0=h, need_state=True)
        assert state is not None
        return _split_parts(out, n_out).transpose(0, 1), state

    def forward_sequence(
        self,
        x: Tensor,
        state: RecurrentState | None = None,
        reset_mask: Tensor | None = None,
        cut_mask: Tensor | None = None,
        n_out: int | None = None,
        exact_flow: Tensor | None = None,
        use_checkpoint: bool = False,
    ) -> tuple[Tensor, RecurrentState]:
        """Restore the first ``n_out`` frames of (B, T, 3, H, W); the rest are only
        read ahead. The returned state continues the stream at frame ``n_out``.

        ``reset_mask`` (B, T): a new scene starts at that frame. ``cut_mask`` (B, T):
        leave the pair ending there out of the photometric flow loss.
        """
        h, w = x.shape[-2:]
        n_out = max(1, x.shape[1] - self.lookahead) if n_out is None else n_out
        x = self.pad(x)
        last = x[:, n_out - 1]
        if state is not None:
            x = torch.cat([state.x_prev[:, None], x], dim=1)
            reset_mask, cut_mask = (
                None if m is None else F.pad(m.bool(), (1, 0), value=False)
                for m in (reset_mask, cut_mask)
            )
        if exact_flow is not None:
            pad_t = x.shape[1] - exact_flow.shape[1]
            exact_flow = F.pad(
                exact_flow,
                (0, x.shape[-1] - w, 0, x.shape[-2] - h, 0, 0, pad_t, 0),
            )
        out, new = self._run(
            x,
            0 if state is None else 1,
            n_out,
            h0=None if state is None else state.h,
            need_state=True,
            reset=reset_mask,
            cut=cut_mask,
            exact_flow=exact_flow,
            use_checkpoint=use_checkpoint,
        )
        assert new is not None
        out = torch.stack(self._crop(out, h, w).chunk(n_out), dim=1)
        return out, RecurrentState(new, last)

    def forward(
        self,
        x: Tensor,
        state: RecurrentState | None = None,
        reset_mask: Tensor | None = None,
        skip_mask: Tensor | None = None,
        cut_mask: Tensor | None = None,
        use_checkpoint: bool = False,
        return_state: bool = False,
        cam_flow: Tensor | None = None,
        n_out: int | None = None,
        layer_flow: Tensor | None = None,
    ) -> Tensor | tuple[Tensor, RecurrentState]:
        """Restore a window's centre frame or a sequence, depending on ``output``.

        ``x`` is (B, T, 3, H, W), or (B, T*3, H, W) as vs-mlrt stacks frames. The
        other arguments are the ones traiNNer's recurrent training passes and need
        ``output: sequence``. ``skip_mask`` (held frames) is accepted and not needed:
        a held frame is restored like any other, and the trainer leaves it out of
        the loss.
        """
        if x.ndim == 4:
            # int(): the frame count is part of the graph, never a dynamic dimension
            frames = int(x.shape[1]) // self.num_in_ch
            b, _, h, w = x.shape
            x = x.view(b, frames, self.num_in_ch, h, w)
        self.flow_aux_loss = self.flow_sup_loss = None
        if self.output == "center":
            return self.forward_center(x)
        out, new = self.forward_sequence(
            x,
            state,
            reset_mask,
            cut_mask,
            n_out,
            _exact_flow(cam_flow, layer_flow, x),
            use_checkpoint,
        )
        return (out, new) if return_state else out


def _exact_flow(cam: Tensor | None, layer: Tensor | None, x: Tensor) -> Tensor | None:
    """Known flow to the previous frame, (B, T, 3, H, W) as (x, y, valid), from a
    camera move ``cam`` (B, T, 4) = (valid, zoom, tx, ty) and/or a dense ``layer``."""
    if cam is None:
        return layer
    h, w = x.shape[-2:]
    xx = torch.arange(w, device=x.device, dtype=torch.float32).view(1, 1, 1, w)
    yy = torch.arange(h, device=x.device, dtype=torch.float32).view(1, 1, h, 1)
    valid, zoom, tx, ty = cam.float()[..., None, None].unbind(2)
    fx = ((zoom - 1) * xx + tx).expand(-1, -1, h, w)
    fy = ((zoom - 1) * yy + ty).expand(-1, -1, h, w)
    inside = (xx + fx >= 0) & (xx + fx <= w - 1) & (yy + fy >= 0) & (yy + fy <= h - 1)
    known = torch.stack([fx, fy, (inside & (valid > 0)).float()], dim=2)
    if layer is None:
        return known
    has_layer = layer[:, :, 2:].flatten(2).amax(2)[..., None, None, None] > 0
    return torch.where(has_layer, layer.float(), known)


@ARCH_REGISTRY.register()
def tfdatv3(
    num_in_ch: int = 3,
    num_out_ch: int = 3,
    scale: int = 4,
    clip_size: int = 5,
    output: str = "center",
    lookahead: int = 2,
    embed_dim: int = 120,
    blocks: str = "lean",
    full_size_path: bool = True,
    num_groups: int = 4,
    depth_per_group: int | None = None,
    encoder_groups: int = 0,
    prop_depth: int = 1,
    state_ch: int | None = None,
    memory_ch: int = 8,
    detail_ch: int = 32,
    num_heads: int = 4,
    window_size: int = 8,
    local_kernel: int = 7,
    ffn_expansion_ratio: float = 2.0,
    aim_reduction_ratio: int = 8,
    group_block_pattern: list[str] | None = None,
    drop_path_rate: float = 0.0,
    mid_dim: int = 64,
    upsampler_type: SampleMods3 = "pixelshuffle",
    hr_refine_blocks: int = 1,
    train_lookahead: list[int] | None = None,
    grad_frames: int = 4,
    train_flow: bool = True,
    flow_aux_weight: float = 0.1,
    flow_aux_smooth_weight: float = 0.1,
    flow_aux_anneal_iters: int = 100000,
    flow_sup_weight: float = 0.1,
) -> TFDATv3:
    return TFDATv3(
        num_in_ch=num_in_ch,
        num_out_ch=num_out_ch,
        scale=scale,
        clip_size=clip_size,
        output=output,
        lookahead=lookahead,
        embed_dim=embed_dim,
        blocks=blocks,
        full_size_path=full_size_path,
        num_groups=num_groups,
        depth_per_group=depth_per_group,
        encoder_groups=encoder_groups,
        prop_depth=prop_depth,
        state_ch=state_ch,
        memory_ch=memory_ch,
        detail_ch=detail_ch,
        num_heads=num_heads,
        window_size=window_size,
        local_kernel=local_kernel,
        ffn_expansion_ratio=ffn_expansion_ratio,
        aim_reduction_ratio=aim_reduction_ratio,
        group_block_pattern=group_block_pattern,
        drop_path_rate=drop_path_rate,
        mid_dim=mid_dim,
        upsampler_type=upsampler_type,
        hr_refine_blocks=hr_refine_blocks,
        train_lookahead=train_lookahead,
        grad_frames=grad_frames,
        train_flow=train_flow,
        flow_aux_weight=flow_aux_weight,
        flow_aux_smooth_weight=flow_aux_smooth_weight,
        flow_aux_anneal_iters=flow_aux_anneal_iters,
        flow_sup_weight=flow_sup_weight,
    )
