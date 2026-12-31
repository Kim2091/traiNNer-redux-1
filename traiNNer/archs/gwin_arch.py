"""GWIN: a gated window network for restoring and upscaling single images.

    y = trunk(shrink(x))
    out = x + grow(y, x)

The trunk works on blocks of up to 4x4 pixels, which makes it fast, but too coarse for
thin lines and texture. So layers at full and half size (``FullSizePath``: ``shrink``
and ``grow``) run around it, and give every size its features back on the way out.

A trunk block (``GWINBlock``) has window attention with narrow queries and keys, then a
small and a large gated filter. Both the blocks and the path came out of a comparison of
twelve networks on degraded animation, where they beat FDAT in quality and speed.

TRGWIN, the video version, has the same trunk under the same names, so it can start from a
GWIN checkpoint.

The exported ops are plain Conv, MatMul, Softmax, Gelu, Slice, Pad and Resize, and the
network has no numbers that depend on the frame's size.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import torch
import torch.nn.functional as F  # noqa: N812
from spandrel.util.timm import DropPath
from torch import Tensor, nn

from traiNNer.utils.registry import ARCH_REGISTRY

# --- blocks ---------------------------------------------------------------------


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


class WindowAttention(nn.Module):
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


class GWINBlock(nn.Module):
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
                WindowAttention(dim, window_size, num_heads, kernel, shift),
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


class GWINGroup(nn.Module):
    """Blocks with alternating plain and shifted windows, then a conv."""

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
                GWINBlock(dim, num_heads, window_size, kernel, rate, i % 2 == 1)
                for i, rate in enumerate(drop_path)
            ]
        )
        self.conv = nn.Conv2d(dim, dim, 3, 1, 1)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.conv(self.blocks(x))


class ResBlock(nn.Module):
    def __init__(self, ch: int, dilation: int = 1) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(ch, ch, 3, 1, dilation, dilation=dilation),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ch, ch, 3, 1, 1),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.body(x)


def smooth_blocks(x: Tensor, block: int) -> Tensor:
    """Blends the borders of ``block`` x ``block`` pixel blocks: every pixel becomes a
    weighted mean of its surroundings (1-2-1 for blocks of 2). The weights cancel exactly
    what repeats from block to block, and nothing is learned."""
    ch = int(x.shape[1])
    line = [(block - abs(i)) / block**2 for i in range(1 - block, block)]
    # a constant, so that ONNX export knows its size
    kernel = [[[[a * b for a in line] for b in line]]] * ch
    weight = torch.tensor(kernel, dtype=x.dtype, device=x.device)
    x = F.pad(x, (block - 1,) * 4, mode="replicate")
    return F.conv2d(x, weight, groups=ch)


# --- start values ---------------------------------------------------------------


def init_blocks(module: nn.Module) -> None:
    """Start values for blocks: inner layers keep the size of the signal,
    layers that add to the features start at a tenth of it. With the usual small start
    (std 0.02) the blocks pass on almost nothing at first and learn much later."""
    for name, m in module.named_modules():
        if isinstance(m, nn.Conv2d):
            adds = name.split(".")[-1] in ("out", "conv")
            fan = m.weight[0].numel()
            nn.init.normal_(m.weight, std=(0.1 if adds else 1.0) * fan**-0.5)
            if m.bias is not None:
                nn.init.zeros_(m.bias)


def init_convs(module: nn.Module) -> None:
    """The usual small start (std 0.02) leaves narrow full-size layers almost without
    signal for hundreds of steps."""
    for m in module.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, a=0.2)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
    for m in module.modules():
        if isinstance(m, ResBlock):
            with torch.no_grad():
                m.body[-1].weight.mul_(0.1)  # type: ignore[union-attr,operator]


# --- network --------------------------------------------------------------------


def up_steps(scale: int) -> list[int]:
    """The enlargements from the trunk's size to HR."""
    return {3: [3], 8: [2, 2, 2]}.get(scale, [2, 2])


class FullSizePath(nn.Module):
    """Layers at full and half size around the trunk, so that small details don't have
    to pass through its blocks of up to 4x4 pixels.

    On the way in, the frame shrinks step by step to the trunk's size (at 3x and more
    the trunk works at LR size already, so there is nothing to shrink). On the way out,
    every size gets its features from the way in back. Starts as "no change".
    """

    def __init__(
        self,
        frame_ch: int,
        picture_ch: int,
        dim: int,
        widths: Sequence[int],
        ups: Sequence[int],
        n_down: int,
        blocks: int,
        smooth_joins: bool = False,
    ) -> None:
        """``ups``: the steps from the trunk's size to HR, with the ``widths`` behind
        them. ``n_down``: how many of them lead to LR size. ``smooth_joins``: blend the
        borders of the trunk's blocks after each of those (``smooth_blocks``). What was
        kept from the way in is added afterwards and stays sharp."""
        super().__init__()
        self.n_down = n_down
        self.steps = tuple(ups)
        self.smooth_joins = smooth_joins
        self.lr_ch = widths[n_down - 1] if n_down else dim  # the way out's, at LR size
        inward = [*reversed(widths[:n_down]), dim]  # from LR size to the trunk's
        self.down = nn.ModuleList()
        for i in range(n_down):
            first = (
                [nn.Conv2d(frame_ch, inward[0], 3, 1, 1)]
                if i == 0
                else [nn.LeakyReLU(0.2), nn.Conv2d(inward[i - 1], inward[i], 3, 2, 1)]
            )
            self.down.append(nn.Sequential(*first, ResBlock(inward[i])))
        self.to_tokens = (
            nn.Sequential(nn.LeakyReLU(0.2), nn.Conv2d(inward[-2], dim, 3, 2, 1))
            if n_down
            else None
        )
        self.up = nn.ModuleList()
        for i, (step, width) in enumerate(zip(ups, widths, strict=True)):
            before = widths[i - 1] if i else dim
            refine = (
                [nn.LeakyReLU(0.2), ResBlock(before), nn.LeakyReLU(0.2)] if i else []
            )
            grow = [nn.Conv2d(before, width * step**2, 1), nn.PixelShuffle(step)]
            self.up.append(nn.Sequential(*refine, *grow))
        self.to_picture = nn.Sequential(
            nn.LeakyReLU(0.2),
            *[ResBlock(widths[-1], 2 if i else 1) for i in range(blocks)],
            nn.LeakyReLU(0.2),
            nn.Conv2d(widths[-1], picture_ch, 3, 1, 1),
        )

    def init_weights(self) -> None:
        init_convs(self)
        nn.init.zeros_(self.to_picture[-1].weight)  # type: ignore[arg-type]

    def encode(self, frame: Tensor) -> tuple[Tensor | None, list[Tensor]]:
        """The frame's tokens for the trunk, and its features for ``decode``."""
        kept = []
        x = frame
        for down in self.down:
            x = down(x)
            kept.append(x)
        return None if self.to_tokens is None else self.to_tokens(x), kept[::-1]

    def decode(
        self,
        x: Tensor,
        kept: Sequence[Tensor],
        at_lr_size: Callable[[Tensor], Tensor] | None = None,
        before_picture: Callable[[Tensor], Tensor] | None = None,
    ) -> Tensor:
        """``at_lr_size`` changes the features where they have LR size,
        ``before_picture`` in front of the last layers."""
        if at_lr_size and not self.n_down:
            x = at_lr_size(x)
        for i, up in enumerate(self.up):
            x = up(x)
            if i < self.n_down:
                if self.smooth_joins:
                    x = smooth_blocks(x, self.steps[i])
                x = x + kept[i]
            if at_lr_size and i == self.n_down - 1:
                x = at_lr_size(x)
        if before_picture is not None:
            x = before_picture(x)
        return self.to_picture(x)


@ARCH_REGISTRY.register()
class GWIN(nn.Module):
    """See the module docstring. Takes images of any size: they are padded inside to
    multiples of ``align`` pixels (32 at 1x, 16 at 2x, 8 above)."""

    def __init__(
        self,
        num_in_ch: int = 3,
        num_out_ch: int = 3,
        scale: int = 4,
        embed_dim: int = 120,
        num_groups: int = 4,
        depth_per_group: int = 4,
        num_heads: int = 4,
        window_size: int = 8,
        local_kernel: int = 7,
        mid_dim: int = 64,
        detail_ch: int = 32,
        hr_refine_blocks: int = 1,
        drop_path_rate: float = 0.0,
    ) -> None:
        super().__init__()
        if scale not in (1, 2, 3, 4, 8):
            raise ValueError(f"scale must be 1, 2, 3, 4 or 8, got {scale}")
        if embed_dim % num_heads:
            raise ValueError("embed_dim must be divisible by num_heads")
        if local_kernel % 2 == 0:
            raise ValueError("local_kernel must be odd")
        self.upscale = scale
        self.res_connect = num_in_ch == num_out_ch
        shrink = 4 // scale if scale <= 2 else 1  # the trunk works at 1/4 or 1/2 there
        self.align = shrink * window_size
        steps = up_steps(scale)
        self.full_size = FullSizePath(
            num_in_ch,
            num_out_ch,
            embed_dim,
            [mid_dim] * (len(steps) - 1) + [detail_ch],
            steps,
            int(math.log2(shrink)),
            hr_refine_blocks,
        )
        self.stem = None if shrink > 1 else nn.Conv2d(num_in_ch, embed_dim, 3, 1, 1)
        depth = depth_per_group
        rates = torch.linspace(0, drop_path_rate, num_groups * depth).tolist()
        self.groups = nn.Sequential(
            *[
                GWINGroup(
                    embed_dim,
                    num_heads,
                    window_size,
                    local_kernel,
                    rates[i * depth : (i + 1) * depth],
                )
                for i in range(num_groups)
            ]
        )
        self.conv_after = nn.Conv2d(embed_dim, embed_dim, 3, 1, 1, bias=False)
        init_convs(self.conv_after)
        if self.stem is not None:
            init_convs(self.stem)
        init_blocks(self.groups)
        self.full_size.init_weights()

    def forward(self, x: Tensor) -> Tensor:
        h, w = x.shape[-2:]
        a, s = self.align, self.upscale
        ph, pw = (a - h % a) % a, (a - w % a) % a
        # always there in an exported graph, which may get other sizes later
        pad = torch.onnx.is_in_onnx_export() or bool(ph or pw)
        if pad:
            x = F.pad(x, (0, pw, 0, ph), mode="replicate")
        tokens, kept = self.full_size.encode(x)
        if self.stem is not None:
            tokens = self.stem(x)
        assert tokens is not None
        y = self.full_size.decode(self.conv_after(self.groups(tokens)) + tokens, kept)
        if self.res_connect:
            y = y + (
                x
                if s == 1
                else F.interpolate(
                    x, scale_factor=float(s), mode="bilinear", align_corners=False
                )
            )
        return y[..., : h * s, : w * s] if pad else y


@ARCH_REGISTRY.register()
def gwin_l(
    num_in_ch: int = 3,
    num_out_ch: int = 3,
    scale: int = 4,
    embed_dim: int = 120,
    num_groups: int = 7,
    depth_per_group: int = 4,
    num_heads: int = 4,
    window_size: int = 8,
    local_kernel: int = 7,
    mid_dim: int = 64,
    detail_ch: int = 32,
    hr_refine_blocks: int = 1,
    drop_path_rate: float = 0.0,
) -> GWIN:
    return GWIN(
        num_in_ch=num_in_ch,
        num_out_ch=num_out_ch,
        scale=scale,
        embed_dim=embed_dim,
        num_groups=num_groups,
        depth_per_group=depth_per_group,
        num_heads=num_heads,
        window_size=window_size,
        local_kernel=local_kernel,
        mid_dim=mid_dim,
        detail_ch=detail_ch,
        hr_refine_blocks=hr_refine_blocks,
        drop_path_rate=drop_path_rate,
    )
