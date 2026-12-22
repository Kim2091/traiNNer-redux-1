"""Train TFDATv3's optical flow (LRFlow) by distillation, before the restoration run.

A large flow network (torchvision's RAFT-large) sees the clean frames. LRFlow sees
only their degraded versions and learns to give the same flow.

    python scripts/training/train_lrflow.py --hr data/clips/hr --out lrflow.safetensors
    python scripts/training/train_lrflow.py --hr data/clips/hr --lr data/clips/lr --scale 2 --out lrflow.safetensors

``--hr`` holds folders of consecutive frames, or files named ``<clip>_<number>``.
With ``--lr`` (same names) the student sees your real LR frames; without it, frames
degraded here (blur, halos, grain, chroma bleed, dot crawl, JPEG blocks, flicker).

What the labels are:
- Teacher flow, kept only where it is believable: forward and backward flow agree,
  and it explains the clean frames at least as well as no motion does. RAFT was
  never trained on flat, line-drawn animation, so it does fail there. Motion out of
  the frame, or beyond the 64 px that LRFlow searches, is left out as well.
- For ``--exact`` of the pairs, exact flow instead: a still under a random camera
  move, with a second picture cut out and moving on its own path.

To start TFDATv3 from the result, make a checkpoint out of it:

    python scripts/training/train_lrflow.py --merge lrflow.safetensors --out v3_init.safetensors

and set ``pretrain_network_g`` to it with ``strict_load_g: false`` and, in
``network_g``, ``train_flow: false``. ``--base`` adds the other weights of a TFDATv3
checkpoint, or of a TFDATv2 one if ``network_g`` has TFDATv2's trunk (``blocks: fdat``
and ``full_size_path: false``).
"""

from __future__ import annotations

import argparse
import math
import re
import statistics
import sys
from collections import deque
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from safetensors.torch import load_file, save_file
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import itertools

from traiNNer.archs.tfdatv3_arch import (
    FlowOutput,
    LRFlow,
    _split,
    flow_smoothness,
    warp,
)

SEARCH = 64  # how far LRFlow looks, in LR pixels
EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
Array = np.ndarray


# --- data -----------------------------------------------------------------------


def find_clips(root: Path) -> list[list[Path]]:
    """Runs of consecutive frames under ``root``, by folder and ``<clip>_<number>``."""
    clips: dict[tuple[str, str], list[tuple[int, Path]]] = {}
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in EXTENSIONS or path.name.startswith("."):
            continue
        match = re.fullmatch(r"(.*?)(\d+)", path.stem)
        name, number = (match[1], int(match[2])) if match else (path.stem, 0)
        clips.setdefault((str(path.parent), name), []).append((number, path))
    runs = []
    for frames in clips.values():
        frames.sort()
        run = [frames[0][1]]
        for (a, _), (b, path) in itertools.pairwise(frames):
            if b != a + 1:
                runs.append(run)
                run = []
            run.append(path)
        runs.append(run)
    return runs


def read(path: Path) -> Array:
    data = np.fromfile(path, np.uint8)  # imread can't open non-ASCII Windows paths
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"could not read {path}")
    return image[..., ::-1].astype(np.float32) / 255


def degrade(frames: list[Array], rng: np.random.Generator) -> list[Array]:
    """Damage consecutive frames alike, with fresh noise in each: what a flow network
    has to see through is that the picture moves while grain changes and the block
    grid stays."""

    def chance(p: float) -> bool:
        return rng.random() < p

    sigma = rng.uniform(0.3, 1.3) if chance(0.7) else 0.0
    halo = rng.uniform(0.3, 1.5) if chance(0.4) else 0.0
    grain = rng.uniform(1, 14) / 255 if chance(0.7) else 0.0
    grain_size = rng.uniform(0.0, 0.9)
    bleed = rng.uniform(0.8, 3.0) if chance(0.5) else 0.0
    crawl = rng.uniform(0.1, 0.5) if chance(0.25) else 0.0
    quality = [int(rng.uniform(12, 85)) for _ in range(rng.integers(0, 3))]
    flicker = rng.uniform(0, 0.03)
    offset = rng.integers(0, 8, 2)
    phase = int(rng.integers(0, 2))
    out = []
    for i, frame in enumerate(frames):
        h, w = frame.shape[:2]
        x = cv2.GaussianBlur(frame, (0, 0), sigma) if sigma else frame
        if halo:
            x = x + halo * (x - cv2.GaussianBlur(x, (0, 0), 1.4))
        ycc = cv2.cvtColor(x.astype(np.float32), cv2.COLOR_RGB2YCrCb)
        if bleed:
            ycc[..., 1:] = cv2.GaussianBlur(ycc[..., 1:], (0, 0), bleed, sigmaY=0.6)
        if crawl:
            edge = np.abs(cv2.Sobel(ycc[..., 1:], cv2.CV_32F, 1, 0)).sum(-1)
            checker = np.indices((h, w)).sum(0) % 2 * 2.0 - 1
            ycc[..., 0] += crawl * edge * checker * (1 if (i + phase) % 2 else -1)
        if grain:
            noise = rng.standard_normal((h, w, 3)).astype(np.float32)
            noise[..., 1:] *= 0.4
            if grain_size > 0.3:
                noise = cv2.GaussianBlur(noise, (0, 0), grain_size)
                noise /= noise[..., 0].std() + 1e-6
            ycc = ycc + grain * noise
        x = cv2.cvtColor(ycc.astype(np.float32), cv2.COLOR_YCrCb2RGB)
        x = x * (1 + rng.uniform(-flicker, flicker))
        x = (np.clip(x, 0, 1) * 255).round().astype(np.uint8)
        dy, dx = offset
        for q in quality:  # one block grid for the whole clip
            x = cv2.copyMakeBorder(x, dy, 0, dx, 0, cv2.BORDER_REPLICATE)
            bgr = np.ascontiguousarray(x[..., ::-1])
            _, code = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, q])
            decoded = cv2.imdecode(code, cv2.IMREAD_COLOR)
            assert decoded is not None
            x = decoded[dy : dy + h, dx : dx + w, ::-1]
        out.append(x.astype(np.float32) / 255)
    return out


def _random_move(rng: np.random.Generator, size: int, reach: float) -> Array:
    """A 2x3 map from source to canvas pixels: shift, small rotation and zoom."""
    length = reach * rng.random() ** 2  # mostly slow, sub-pixel moves included
    angle = rng.uniform(0, 2 * math.pi)
    still = rng.random() < 0.15
    turn = 0.0 if still or rng.random() < 0.5 else rng.normal(0, 0.03)
    zoom = 1.0 if still or rng.random() < 0.5 else 1 + rng.normal(0, 0.03)
    if still:
        length = 0.0
    c, s = zoom * math.cos(turn), zoom * math.sin(turn)
    m = np.array([[c, -s], [s, c]])
    centre = np.array([size / 2, size / 2])
    shift = length * np.array([math.cos(angle), math.sin(angle)])
    return np.concatenate([m, (centre - m @ centre + shift)[:, None]], axis=1)


def exact_pair(
    back: Array, front: Array, rng: np.random.Generator, reach: float
) -> tuple[Array, Array, Array, Array]:
    """(target, source, flow, visible) of a picture moving behind a cut-out one."""
    size = back.shape[0]
    grid = np.stack(np.meshgrid(np.arange(size), np.arange(size)), -1).astype(float)
    blob = cv2.GaussianBlur(
        rng.standard_normal((size, size)).astype(np.float32), (0, 0), size / 9
    )
    centre = rng.uniform(0.25, 0.75, 2) * size
    radius = rng.uniform(0.15, 0.4) * size
    dist = np.linalg.norm(grid - centre, axis=-1) / radius
    mask = (dist + 0.35 * blob / (blob.std() + 1e-6) < 1).astype(np.float32)
    if rng.random() < 0.3:
        mask[:] = 0  # camera move only
    moves = [_random_move(rng, size, reach) for _ in range(2)]
    flags = cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP
    b2, f2 = (
        cv2.warpAffine(im, m, (size, size), flags=flags, borderMode=cv2.BORDER_REFLECT)
        for im, m in zip((back, front), moves, strict=True)
    )
    mask2 = cv2.warpAffine(
        mask, moves[1], (size, size), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    )
    target = back * (1 - mask[..., None]) + front * mask[..., None]
    source = b2 * (1 - mask2[..., None]) + f2 * mask2[..., None]
    flows = []
    for m in moves:
        inverse = np.linalg.inv(m[:, :2])
        flows.append((grid - m[:, 2]) @ inverse.T - grid)
    flow = np.where(mask[..., None] > 0.5, flows[1], flows[0]).astype(np.float32)
    at = (grid + flow).astype(np.float32)
    covered = cv2.remap(mask2, at[..., 0], at[..., 1], cv2.INTER_LINEAR) > 0.5
    inside = ((at >= 0) & (at <= size - 1)).all(-1)
    visible = inside & ~(covered & (mask < 0.5))
    return target.clip(0, 1), source.clip(0, 1), flow, visible.astype(np.float32)


class FlowPairs(Dataset[dict[str, Tensor]]):
    """Pairs of clean and degraded frames at LR size, with exact flow where known."""

    def __init__(
        self,
        hr: list[Path],
        lr: list[Path] | None,
        scale: int,
        crop: int,
        length: int,
        exact: float,
        max_gap: int,
        reach: float,
        seed: int,
    ) -> None:
        self.frames: list[Path] = []
        self.pairs: list[tuple[Path, Path]] = []
        self.lr_of: dict[Path, Path] = {}
        for i, root in enumerate(hr):
            for run in find_clips(root):
                self.frames += run
                for gap in range(1, max_gap + 1):
                    self.pairs += list(zip(run, run[gap:], strict=False))
                if lr:
                    for path in run:
                        self.lr_of[path] = lr[i] / path.relative_to(root)
        if not self.frames:
            raise ValueError(f"no images under {', '.join(map(str, hr))}")
        self.exact = exact if self.pairs else 1.0
        self.scale, self.crop, self.length = scale, crop, length
        self.reach, self.seed = reach, seed

    def __len__(self) -> int:
        return self.length

    def _crop(self, images: list[Array], rng: np.random.Generator) -> list[Array]:
        """The same crop and flip of aligned images, all at LR size."""
        n = self.crop
        h, w = images[0].shape[:2]
        if h < n or w < n:
            grow = max(n / h, n / w)
            size = (max(n, round(w * grow)), max(n, round(h * grow)))
            images = [
                cv2.resize(im, size, interpolation=cv2.INTER_CUBIC) for im in images
            ]
            h, w = size[::-1]
        y, x = int(rng.integers(0, h - n + 1)), int(rng.integers(0, w - n + 1))
        images = [im[y : y + n, x : x + n] for im in images]
        return [im[:, ::-1] for im in images] if rng.random() < 0.5 else images

    def _clean(self, path: Path) -> Array:
        image = read(path)
        if self.scale > 1:
            h, w = image.shape[0] // self.scale, image.shape[1] // self.scale
            image = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
        return image

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        rng = np.random.default_rng((self.seed, index))
        n = self.crop
        flow, visible = np.zeros((n, n, 2), np.float32), np.zeros((n, n), np.float32)
        known = rng.random() < self.exact
        if known:
            back, front = (
                self._crop([self._clean(self.frames[i])], rng)[0]
                for i in rng.integers(0, len(self.frames), 2)
            )
            target, source, flow, visible = exact_pair(back, front, rng, self.reach)
            seen = degrade([target, source], rng)
        else:
            pair = self.pairs[int(rng.integers(0, len(self.pairs)))]
            if rng.random() < 0.5:
                pair = pair[::-1]
            images = [self._clean(p) for p in pair]
            if self.lr_of:
                images += [read(self.lr_of[p]) for p in pair]
                if len({im.shape for im in images}) > 1:
                    raise ValueError(
                        f"{self.lr_of[pair[0]]} is not 1/{self.scale} the size of {pair[0]}"
                    )
            target, source, *seen = self._crop(images, rng)
            seen = seen or degrade([target, source], rng)

        def tensor(a: Array) -> Tensor:
            return torch.from_numpy(np.ascontiguousarray(a, np.float32)).movedim(-1, 0)

        return {
            "target": tensor(target),
            "source": tensor(source),
            "lr_target": tensor(seen[0]),
            "lr_source": tensor(seen[1]),
            "flow": tensor(flow),
            "visible": torch.from_numpy(visible)[None],
            "known": torch.tensor(known),
        }


# --- teacher and losses -----------------------------------------------------------


FlowFn = Callable[[Tensor, Tensor], Tensor]


def raft_large(device: torch.device, updates: int = 12) -> FlowFn:
    """flow(target, source) for frames in 0..1: where each target pixel is in source.

    It sees the frames enlarged 2x: on exact motion that cut its error from 0.10 to
    0.04 px, and next to motion edges from 0.45 to 0.17 px.
    """
    from torchvision.models.optical_flow import Raft_Large_Weights
    from torchvision.models.optical_flow import raft_large as build

    net = build(weights=Raft_Large_Weights.C_T_SKHT_V2).to(device).eval()

    @torch.no_grad()
    def flow(target: Tensor, source: Tensor) -> Tensor:
        target, source = (
            F.interpolate(x, scale_factor=2.0, mode="bicubic").clamp(0, 1) * 2 - 1
            for x in (target, source)
        )
        found = net(target, source, num_flow_updates=updates)[-1]
        return F.avg_pool2d(found, 2) / 2

    return flow


def warp_by(x: Tensor, flow: Tensor) -> Tensor:
    return warp(x, _split(torch.zeros_like(flow), flow))


@torch.no_grad()
def teacher_labels(
    teacher: FlowFn, target: Tensor, source: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """(flow, believable, visible) from the clean frames."""
    forth = teacher(target, source)
    back = warp_by(teacher(source, target), forth)
    size = forth.square().sum(1, keepdim=True) + back.square().sum(1, keepdim=True)
    agree = (forth + back).square().sum(1, keepdim=True) < 0.01 * size + 0.5

    def error(x: Tensor) -> Tensor:
        diff = (x - target).abs().mean(1, keepdim=True)
        return F.avg_pool2d(diff, 7, 1, 3, count_include_pad=False)

    useful = error(warp_by(source, forth)) <= error(source) + 0.002
    h, w = forth.shape[-2:]
    x = forth[:, :1] + torch.arange(w, device=forth.device)
    y = forth[:, 1:] + torch.arange(h, device=forth.device).view(-1, 1)
    visible = agree & (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)
    # Labels that can't be reached make the training blow up: their error stays huge.
    near = forth.abs().amax(1, keepdim=True) <= SEARCH
    return forth, (visible & useful & near).float(), visible.float()


class OutlierGuard:
    """Tells which training steps to skip: those whose gradient is far larger than usual.
    A few of them in a row can send the flow to infinity."""

    def __init__(self, factor: float = 10.0, window: int = 200) -> None:
        self.factor = factor
        self.recent: deque[float] = deque(maxlen=window)
        self.skipped = 0

    def __call__(self, norm: float) -> bool:
        usual = statistics.median(self.recent) if len(self.recent) >= 50 else math.inf
        skip = not norm <= self.factor * usual  # also true for NaN
        self.skipped += skip
        if math.isfinite(norm):
            self.recent.append(norm)
        return skip


def flow_loss(
    out: FlowOutput, flow: Tensor, valid: Tensor, visible: Tensor, clean: Tensor
) -> tuple[Tensor, dict[str, float]]:
    pred = out.flow.total().float()

    def mean(x: Tensor, weight: Tensor) -> Tensor:
        return (x * weight).sum() / weight.sum().clamp_min(1.0)

    error = (pred - flow).abs().sum(1, keepdim=True)
    log_b, occluded = out.reliability.float().chunk(2, dim=1)
    log_b = F.interpolate(log_b, scale_factor=4.0, mode="bilinear").clamp(-3, 5)
    nll = mean(error.detach() * torch.exp(-log_b) + log_b, valid)

    coarse = pred.new_zeros(())
    for i, (level, stride) in enumerate(reversed(out.levels)):
        # Against every pixel under the vector, not their mean: at a motion edge the
        # mean is a motion that neither side has, while this settles on the larger side.
        full = F.interpolate(level.float() * stride, scale_factor=float(stride))
        gap = (full - flow).abs().sum(1, keepdim=True)
        coarse = coarse + 0.8**i * mean(gap, valid)

    hidden = 1 - F.avg_pool2d(visible, 4)
    occlusion = F.binary_cross_entropy_with_logits(occluded, hidden)
    # no label: follow the surroundings, except across edges of the clean picture
    smooth = flow_smoothness(pred * (1 - valid) + (pred * valid).detach(), clean)
    total = (
        mean(error, valid) + 0.3 * coarse + 0.1 * nll + 0.2 * occlusion + 0.05 * smooth
    )
    return total, {"epe": float(mean(error, valid)), "occ": float(occlusion)}


# --- commands -----------------------------------------------------------------------


@torch.no_grad()
def evaluate(
    methods: dict[str, tuple[FlowFn, bool]], loader: DataLoader, device: torch.device
) -> dict[str, dict[str, float]]:
    """End-point error of ``name: (flow function, sees the clean frames)`` on pairs with
    exact flow, over visible pixels: all, those moving more than 1 px, and the share
    of moving pixels more than 1 px off."""
    sums = {name: np.zeros(5) for name in methods}
    for cpu_batch in loader:
        batch = {k: v.to(device) for k, v in cpu_batch.items()}
        valid = batch["visible"] * batch["known"].view(-1, 1, 1, 1)
        moving = valid * (batch["flow"].norm(dim=1, keepdim=True) > 1)
        for name, (method, clean) in methods.items():
            pre = "" if clean else "lr_"
            pred = method(batch[f"{pre}target"], batch[f"{pre}source"]).float()
            err = (pred - batch["flow"]).norm(dim=1, keepdim=True)
            sums[name] += [
                float((err * valid).sum()),
                float(valid.sum()),
                float((err * moving).sum()),
                float(moving.sum()),
                float(((err > 1) * moving).sum()),
            ]
    return {
        name: {"epe": s[0] / s[1], "epe_moving": s[2] / s[3], "off_1px": s[4] / s[3]}
        for name, s in sums.items()
    }


def student(net: LRFlow) -> FlowFn:
    def flow(target: Tensor, source: Tensor) -> Tensor:
        return net(source, target).flow.total()

    return flow


def merge(flow_path: Path, base_path: Path | None, out: Path) -> None:
    """One checkpoint with a base network's weights and these flow weights."""
    state: dict[str, Tensor] = {}
    if base_path:
        if base_path.suffix == ".safetensors":
            state = load_file(str(base_path))
        else:
            state = torch.load(base_path, map_location="cpu", weights_only=True)
        for key in ("params_ema", "params"):
            if key in state:
                state = state[key]  # type: ignore[assignment]
                break
        if any(k.startswith("temporal_fusion.") for k in state):
            print(
                "The base is a TFDATv2 model. Only TFDATv2's trunk can use it: set "
                "blocks: fdat and full_size_path: false in network_g."
            )
        old = ("flow_net.", "temporal_fusion.", "align_refine.")
        state = {k: v for k, v in state.items() if not k.startswith(old)}
    state |= {f"flow_net.{k}": v for k, v in load_file(str(flow_path)).items()}
    save_file({k: v.contiguous().clone() for k, v in state.items()}, str(out))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--hr", type=Path, nargs="+", help="folders of clean frames")
    parser.add_argument("--lr", type=Path, nargs="+", help="real LR frames, same names")
    parser.add_argument(
        "--val-hr", type=Path, nargs="+", help="clean stills to test on"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scale", type=int, default=1, help="HR size / LR size")
    parser.add_argument("--iters", type=int, default=100_000)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument(
        "--crop", type=int, default=256, help="LR pixels, multiple of 16"
    )
    parser.add_argument("--rate", type=float, default=4e-4, help="learning rate")
    parser.add_argument("--exact", type=float, default=0.3, help="share of exact pairs")
    parser.add_argument(
        "--reach", type=float, default=48, help="longest exact move, px"
    )
    parser.add_argument("--max-gap", type=int, default=2, help="frames between a pair")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--init", type=Path, help="LRFlow weights to continue from")
    parser.add_argument("--save-every", type=int, default=5000)
    parser.add_argument(
        "--merge", type=Path, help="LRFlow weights to merge, no training"
    )
    parser.add_argument("--base", type=Path, help="with --merge: TFDATv2 or v3 weights")
    args = parser.parse_args()

    if args.merge:
        merge(args.merge, args.base, args.out)
        print(f"Saved {args.out.absolute()}")
        return
    if not args.hr:
        parser.error("--hr is required for training")
    if args.lr and len(args.lr) != len(args.hr):
        parser.error("--lr needs one folder for each --hr folder")
    if args.crop % 16:
        parser.error("--crop must be a multiple of 16")

    torch.manual_seed(0)
    device = torch.device(args.device)
    net = LRFlow().to(device).train()
    if args.init:
        net.load_state_dict(load_file(str(args.init)))
    data = FlowPairs(
        args.hr, args.lr, args.scale, args.crop, args.iters * args.batch, args.exact,
        args.max_gap, args.reach, seed=1,
    )  # fmt: skip
    print(f"{len(data.frames)} frames, {len(data.pairs)} pairs")
    if not data.pairs:
        print(
            "No consecutive frames: training on exact pairs only, without the teacher"
        )
    teacher = raft_large(device) if data.exact < 1 else None
    loader = DataLoader(
        data, args.batch, num_workers=args.workers, pin_memory=device.type == "cuda"
    )
    val = None
    if args.val_hr:
        pairs = FlowPairs(
            args.val_hr, None, args.scale, args.crop, 64, 1.0, 1, args.reach, seed=2
        )
        val = DataLoader(pairs, args.batch)
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.rate, weight_decay=1e-5)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, args.rate, total_steps=args.iters + 1, pct_start=0.05
    )

    guard = OutlierGuard()

    def save() -> None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        save_file(net.state_dict(), str(args.out))

    for step, cpu_batch in enumerate(loader, 1):
        batch = {k: v.to(device, non_blocking=True) for k, v in cpu_batch.items()}
        flow, valid, visible = batch["flow"], batch["visible"], batch["visible"]
        if teacher and not batch["known"].all():
            t_flow, t_valid, t_visible = teacher_labels(
                teacher, batch["target"], batch["source"]
            )
            known = batch["known"].view(-1, 1, 1, 1)
            flow = torch.where(known, flow, t_flow)
            valid = torch.where(known, valid, t_valid)
            visible = torch.where(known, visible, t_visible)
        with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
            out = net(batch["lr_source"], batch["lr_target"])
        loss, parts = flow_loss(out, flow, valid, visible, batch["target"])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        if not guard(float(norm)):
            optimizer.step()
        schedule.step()
        if step % 100 == 0:
            print(f"{step}: loss {loss.item():.3f}, " + ", ".join(f"{k} {v:.3f}" for k, v in parts.items()) + f", skipped {guard.skipped}", flush=True)  # fmt: skip
        if step % args.save_every == 0 or step == args.iters:
            save()
            if val:
                net.eval()
                methods: dict[str, tuple[FlowFn, bool]] = {
                    "LRFlow on LR": (student(net), False)
                }
                if teacher:
                    methods["teacher on LR"] = (teacher, False)
                for name, result in evaluate(methods, val, device).items():
                    print(f"  {name}: " + ", ".join(f"{k} {v:.3f}" for k, v in result.items()), flush=True)  # fmt: skip
                net.train()
    print(f"Saved {args.out.absolute()}")


if __name__ == "__main__":
    main()
