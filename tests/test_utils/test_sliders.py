"""The targets that teach a network its sliders, and the loss against its own grid."""

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor
from traiNNer.utils.grid_loss import draw_shift, grid_loss, roll
from traiNNer.utils.sliders import draw_sliders, lr_noise, slider_target


def picture(n: int, size: int) -> Tensor:
    """Smooth areas, edges and fine texture."""
    g = torch.Generator().manual_seed(1)
    out = torch.zeros(n, 3, size, size)
    for cells, weight in ((4, 0.5), (16, 0.3), (size // 2, 0.2)):
        noise = torch.rand(n, 3, cells, cells, generator=g)
        mode = "nearest" if cells == 16 else "bicubic"
        out += weight * F.interpolate(noise, (size, size), mode=mode)
    return out.clamp(0, 1)


def test_noise_is_found_behind_blur_and_brightness() -> None:
    """The estimate is the noise that was added, not the detail that the LR lost."""
    hr = picture(2, 128)
    blurred = F.avg_pool2d(F.pad(hr, (2, 2, 2, 2), mode="replicate"), 5, 1)
    clean = F.interpolate(blurred, (64, 64), mode="area") * 0.8 + 0.05
    noise = 0.04 * torch.randn(clean.shape, generator=torch.Generator().manual_seed(2))
    found = lr_noise(clean + noise, hr)
    match = F.cosine_similarity(found.flatten(1), noise.flatten(1))
    assert match.min() > 0.9
    assert lr_noise(clean, hr).std() < 0.15 * noise.std()


def test_noise_of_flat_pictures() -> None:
    flat = torch.full((1, 3, 32, 32), 0.5)
    assert lr_noise(flat, flat).abs().max() < 1e-5


def test_target_follows_the_values() -> None:
    hr = picture(1, 128)
    lq = F.interpolate(hr, (64, 64), mode="area") + 0.05 * torch.randn(1, 3, 64, 64)

    def fine(x: Tensor) -> float:
        return float((x[..., 1:] - x[..., :-1]).abs().mean())

    def target(*values: float) -> Tensor:
        return slider_target(lq, hr, torch.tensor([values]))

    torch.testing.assert_close(target(1, 1, 1), hr, atol=2e-3, rtol=0)
    torch.testing.assert_close(target(1, 1, 0), target(1, 1, 1))
    assert fine(target(1, 0, 1)) < 0.8 * fine(hr) < fine(hr) < fine(target(1, 1.5, 1))
    steps = [float((target(v, 1, 1) - hr).abs().mean()) for v in (1.0, 0.5, 0.0)]
    assert steps[0] < steps[1] < steps[2]


def test_drawn_values() -> None:
    values = draw_sliders(4000, 0.5, 1.5, torch.device("cpu"))
    assert values.shape == (4000, 3)
    assert values.min() >= 0 and values[:, 1].max() <= 1.5 and values[:, 0].max() <= 1
    assert values[:, 1].max() > 1.4
    share = (values[:, :2] == 1).float().mean(0)
    assert ((share > 0.45) & (share < 0.55)).all()
    assert (values[:, 2] == values[0, 2]).all()
    assert (draw_sliders(50, 0.0, 1.5, torch.device("cpu")) == 1).all()


def test_grid_loss_sees_what_stays_in_place() -> None:
    hr = picture(1, 64)
    grid = torch.zeros_like(hr)
    grid[..., ::4] = 0.02
    seen = set()
    for _ in range(40):
        down, right = draw_shift(2, torch.device("cpu"))
        seen.add((int(down), int(right)))
        # the same picture, moved along; the grid stays where it is
        moved = roll(roll(hr, down * 2, right * 2) + grid, -down * 2, -right * 2)
        loss = grid_loss(hr + grid, moved, 12)
        assert (loss > 5e-3) == bool(right)
        torch.testing.assert_close(roll(roll(hr, down, right), -down, -right), hr)
    assert seen == {(0, 1), (1, 0), (1, 1)}
