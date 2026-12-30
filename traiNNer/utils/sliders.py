"""Training targets for a generator whose result can be adjusted after training.

A network with ``sliders`` takes three values per clip (``SLIDERS`` in
``trgwin_arch.py``; 1 is the normal value of each). It learns them from targets that
are changed to match values drawn at random:

- noise removal, 0 to 1: the target keeps the rest of the LR's own noise.
- sharpness, 0 to ``max_sharpness``: below 1 a softer HR, above 1 a sharpened one.
- detail, 0 to 1: the share of the GAN loss (and of any other loss in
  ``detail_losses``). Losses are averages over the batch, so all of it gets the same
  value.

The noise needs no labels, see ``lr_noise``. It is an estimate: in a test on heavily
damaged video tape its strength was right (1.1 times the real noise), but only 0.6 of it
matched, the rest was other damage. With plain blur and noise it is over 0.9.
"""

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor

SOFT_SIGMA = 1.15  # blur of the HR at sharpness 0, in HR pixels
SHARPEN_SIGMA = 1.0  # what sharpness above 1 adds more of: detail finer than this
# The LR counts as the HR behind a filter of this size, in LR pixels, by scale. Fewer
# at a high scale, where each one stands for more HR pixels.
NOISE_FILTER = {1: 7, 2: 5}
LUMA = (0.299, 0.587, 0.114)
LUMA_FILTER = 5  # and of its luma, since video blurs colors more than brightness


def draw_sliders(
    batch: int, change_prob: float, max_sharpness: float, device: torch.device
) -> Tensor:
    """(batch, 3) random values. Each one stays at 1 with 1 - ``change_prob``."""
    change = torch.rand(batch, 3, device=device) < change_prob
    value = torch.rand(batch, 3, device=device)
    value[:, 1] *= max_sharpness
    # the far ends are what people compare first, and a uniform draw never hits them
    off = torch.rand(batch, 3, device=device) < 0.25
    off[:, 1] = False
    value = torch.where(off, 0.0, value)
    values = torch.where(change, value, 1.0)
    values[:, 2] = values[0, 2]
    return values


def _blur(x: Tensor, sigma: Tensor, r: int = 4) -> Tensor:
    """Gaussian blur of (N, C, H, W) with one sigma per picture, cut off at ``r``."""
    n, c, h, w = x.shape
    at = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-0.5 * (at / sigma.clamp_min(0.05).view(-1, 1)) ** 2)
    k = (k / k.sum(1, keepdim=True)).repeat_interleave(c, 0)
    y = F.pad(x, (r, r, r, r), mode="replicate").reshape(1, n * c, h + 2 * r, w + 2 * r)
    y = F.conv2d(y, k.view(n * c, 1, 1, -1), groups=n * c)
    y = F.conv2d(y, k.view(n * c, 1, -1, 1), groups=n * c)
    return y.view(n, c, h, w)


def _around(x: Tensor, k: int) -> Tensor:
    """(N, C, H, W) -> (N, C * k * k, H * W): the pixels around each pixel."""
    r = k // 2
    return F.unfold(F.pad(x, (r, r, r, r), mode="replicate"), k)


def lr_noise(lq: Tensor, gt: Tensor) -> Tensor:
    """An estimate of the noise in the LR frames (N, 3, h, w), given their HR.

    For every picture and channel, the best filter from the HR to the LR is solved for
    (blur, shrinking and contrast in one). What it can't explain is noise, but also other
    damage: slow color changes, which are left out, and halos or compression around
    edges. Noise is about as strong everywhere, so busy places are capped at the strength
    of the quiet ones.
    """
    n, c, h, w = lq.shape
    scale = gt.shape[-1] // w
    k = NOISE_FILTER.get(scale, 3)
    with torch.autocast(lq.device.type, enabled=False):
        lq, gt = lq.float(), gt.float()
        # every LR pixel next to the HR pixels around it
        own = F.pixel_unshuffle(gt.reshape(n * c, 1, *gt.shape[-2:]), scale)
        luma = F.avg_pool2d(gt, scale) * gt.new_tensor(LUMA).view(1, 3, 1, 1)
        luma = _around(luma.sum(1, keepdim=True), LUMA_FILTER)
        a = torch.cat([_around(own, k), luma.repeat_interleave(c, 0)], dim=1)
        y = lq.reshape(n * c, 1, h * w)
        # A crop doesn't show what lies past its border, so the fit leaves that out.
        r = max(k, LUMA_FILTER) // 2
        inside = F.pad(lq.new_ones(h - 2 * r, w - 2 * r), (r, r, r, r)).flatten()
        share = inside / inside.sum()
        # around the mean, which takes the place of a constant term
        a = a - (a * share).sum(2, keepdim=True)
        y = y - (y * share).sum(2, keepdim=True)
        # keeps flat pictures solvable; far below the energy of any visible detail
        ridge = 1e-6 * torch.eye(a.shape[1], device=lq.device)
        fit = (a * share).transpose(1, 2)
        weights = torch.linalg.solve(a @ fit + ridge, (y @ fit).transpose(1, 2))
        rest = (y - weights.transpose(1, 2) @ a).view(n, c, h, w)

        wide = lq.new_full((n,), 2.0)
        rest = rest - _blur(rest, wide, 6)
        level = _blur(rest.square().mean(1, keepdim=True), wide, 6).sqrt()
        quiet = level.flatten(1).quantile(0.25, dim=1).view(n, 1, 1, 1)
        rest = rest * (quiet / level.clamp_min(1e-5)).clamp(max=1)
    return rest


def slider_target(lq: Tensor, gt: Tensor, values: Tensor) -> Tensor:
    """The HR (N, C, H, W) as a network set to ``values`` (N, 3) should restore it.
    ``lq``: the LR of the same frames."""
    noise, sharpness = values[:, 0].view(-1, 1, 1, 1), values[:, 1]
    target = _blur(gt, SOFT_SIGMA * (1 - sharpness).clamp_min(0))
    more = (sharpness - 1).clamp_min(0).view(-1, 1, 1, 1)
    target = target + more * (gt - _blur(gt, torch.full_like(sharpness, SHARPEN_SIGMA)))
    left = F.interpolate(lr_noise(lq, gt), gt.shape[-2:], mode="bicubic").to(gt.dtype)
    return (target + (1 - noise) * left).clamp(0, 1)
