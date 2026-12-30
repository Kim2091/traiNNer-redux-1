"""A loss against the grid that a network draws by itself (grid_loss_weight).

A network that packs blocks of pixels into its channels (TRGWIN at 1x and 2x) leaves a
faint pattern with the period of these blocks, which grows with perceptual and GAN
losses. Real detail moves along when the input moves; this pattern stays where it is.
So the clip is restored a second time, moved by a part of a block, and both results
should agree.
"""

import torch
from torch import Tensor


def draw_shift(block: int, device: torch.device) -> tuple[Tensor, Tensor]:
    """Down and right, in LR pixels: part of a block in at least one direction. Drawn on
    the GPU, so it works in a recorded CUDA graph."""
    at = torch.randint(1, block * block, (1,), device=device)
    return at // block, at % block


def roll(x: Tensor, down: Tensor, right: Tensor) -> Tensor:
    """``torch.roll`` over height and width with the amounts on the GPU."""
    h, w = x.shape[-2:]
    rows = (torch.arange(h, device=x.device) - down) % h
    cols = (torch.arange(w, device=x.device) - right) % w
    return x.index_select(-2, rows).index_select(-1, cols)


def grid_loss(output: Tensor, moved: Tensor, margin: int) -> Tensor:
    """``moved``: the second result, moved back. The ``margin`` is left out, because the
    picture wraps around there."""
    inside = (..., slice(margin, -margin), slice(margin, -margin))
    diff = output[inside].float() - moved[inside].float()
    return (diff.square() + 1e-7).sqrt().mean()
