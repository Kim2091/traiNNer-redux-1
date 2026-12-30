"""Export TRGWIN as a stream step: frames and a state in, frames and a state out.

``convert_to_onnx.py`` exports the window graph (one input, one output, no state),
which any vs-mlrt host runs today. This graph is the cheaper way to run the same
weights: the past is carried in the state instead of being read again for every
frame. It needs a host that feeds ``state_out`` back in, such as Vapourkit.

    python scripts/onnx/export_trgwin_stream.py -opt options/onnx/TRGWIN/my.yml --frames 4 --lookahead 2

Inputs, for N = ``--frames`` and K = ``--lookahead`` (H and W multiples of the
printed spatial multiple; the host pads and crops):
    frames     (1, 3 * (1 + N + K), H, W)  RGB 0..1: the last frame of the previous
                                           call, the N frames to restore, then the
                                           K frames after them
    state      (1, S, H, W)                the previous call's state_out
    sliders    (1, 3)                      only for a model with sliders: noise removal
                                           0..1, sharpness 0..1.5, detail 0..1; they may
                                           change from call to call. --slider-values
                                           fixes them, and the input is left out

Outputs:
    output     (1, 3 * N, H * scale, W * scale)
    state_out  (1, S, H, W)

- FP32 at a dynamic size suits a host that converts the graph itself. Vapourkit's
  TensorRT builder does. With --size, bf16 and fp16 convert in seconds; a dynamic
  bf16 graph takes minutes.
- Opset 19 is the default because ONNX Runtime's DirectML runs the fp32 Gelu of opset
  20 on the CPU, once per block. BF16 graphs are raised to opset 22, the first one
  with bf16 convolutions.
- The states are moved with GridSample, much faster in TensorRT than the lookup of
  --warp lookup. Its coordinates must stay fp32: Vapourkit's builder and --dtype see
  to that, other converters shift the picture by several pixels.
- Start, seek or scene cut: pass an all-zero state. The first frame is then ignored
  (pass any frame).
- End of the video: repeat the last frame as the look-ahead.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import onnx
import torch
import yaml
from torch import Tensor, nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from traiNNer.archs.trgwin_arch import SLIDERS, TRGWIN  # noqa: E402


class StreamStep(nn.Module):
    def __init__(self, net: TRGWIN, frames: int, lookahead: int) -> None:
        super().__init__()
        self.net = net
        self.frames, self.lookahead = frames, lookahead

    def forward(
        self, frames: Tensor, state: Tensor, sliders: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        c = self.net.num_in_ch
        b, _, h, w = frames.shape
        clip = frames.view(b, 1 + self.frames + self.lookahead, c, h, w)
        out, state = self.net.forward_stream(clip, state, self.lookahead, sliders)
        h, w = out.shape[-2:]
        return out.reshape(b, self.frames * c, h, w), state


def coordinate_nodes(model: onnx.ModelProto) -> list[str]:
    """Every GridSample and the nodes that compute its coordinates, back to the whole
    pixels (integers) and the small remainder. In bf16 the picture would shift by
    several pixels, so they all have to stay fp32."""
    made_by = {out: node for node in model.graph.node for out in node.output}
    todo = [node for node in model.graph.node if node.op_type == "GridSample"]
    found = {node.name for node in todo}
    inputs = [node.input[1] for node in todo]
    while inputs:
        node = made_by.get(inputs.pop())
        # Split or Slice: x and y of the remainder, which is small and may be bf16
        if node is None or node.name in found or node.op_type in ("Split", "Slice"):
            continue
        found.add(node.name)
        if node.op_type != "Cast":  # behind a Cast come the integers
            inputs += node.input
    return sorted(found)


# ops that only move, add up or weigh values
PASS_ON = {
    "Add", "Cast", "Concat", "Expand", "Gather", "Identity", "Mul", "Reshape",
    "Resize", "Slice", "Split", "Squeeze", "Sub", "Transpose", "Unsqueeze",
}  # fmt: skip


def picture_nodes(model: onnx.ModelProto) -> list[str]:
    """The way of the input picture to the output, up to the last convolution. bf16
    knows about 200 steps between black and white, which would show as banding."""
    made_by = {out: node for node in model.graph.node for out in node.output}
    found: set[str] = set()
    inputs = [model.graph.output[0].name]
    while inputs:
        node = made_by.get(inputs.pop())
        if node is None or node.name in found or node.op_type not in PASS_ON:
            continue
        found.add(node.name)
        inputs += node.input
    return sorted(found)


def export_stream(
    net: TRGWIN,
    path: Path,
    frames: int = 1,
    lookahead: int = 2,
    size: tuple[int, int] | None = None,
    opset: int = 19,
    fast_warp: bool = True,
    fix_sliders: bool = False,
) -> None:
    """Write the FP32 graph. ``size`` (H, W) fixes the frame size; None leaves it
    dynamic. ``fast_warp`` moves the states with GridSample instead of a lookup.
    ``fix_sliders`` builds the network's ``slider_values`` in, without an input."""
    h, w = size or (4 * net.align, 6 * net.align)
    if h % net.align or w % net.align:
        raise ValueError(f"size must be a multiple of {net.align}, got {h}x{w}")
    # eval() on the wrapper: the exporter puts the wrapper's own mode back afterwards
    step = StreamStep(net, frames, lookahead).eval()
    names = {"inputs": ["frames", "state"], "outputs": ["output", "state_out"]}
    extra: tuple[Tensor, ...] = ()
    if net.sliders is not None and not fix_sliders:
        names["inputs"].append("sliders")
        extra = (torch.tensor([net.slider_values]),)
    axes = {n: {2: "height", 3: "width"} for n in ("frames", "state", "state_out")}
    axes["output"] = {2: "out_height", 3: "out_width"}
    count = net.num_in_ch * (1 + frames + lookahead)
    before, net.grid_sample = net.grid_sample, fast_warp
    try:
        with torch.inference_mode():
            torch.onnx.export(
                step,
                (
                    torch.rand(1, count, h, w),
                    torch.zeros(1, net.stream_state_ch, h, w),
                    *extra,
                ),
                str(path),
                dynamo=False,
                opset_version=opset,
                input_names=names["inputs"],
                output_names=names["outputs"],
                dynamic_axes=None if size else axes,
            )
    finally:
        net.grid_sample = before


def load_net(config: dict[str, Any], weights: str | None) -> TRGWIN:
    options = {k: v for k, v in config["network_g"].items() if k != "type"}
    net = TRGWIN(scale=config.get("scale", 4), **options)
    if weights:
        if weights.endswith(".safetensors"):
            from safetensors.torch import load_file

            state: dict[str, Any] = load_file(weights)
        else:
            state = torch.load(weights, map_location="cpu", weights_only=True)
        for key in ("params_ema", "params"):
            if key in state:
                state = state[key]
                break
        net.load_state_dict(state)
    return net.eval()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("-opt", required=True, help="ONNX config (network_g, path)")
    parser.add_argument("--weights", help="overrides path.pretrain_network_g")
    parser.add_argument("--frames", type=int, default=1, help="frames per call")
    parser.add_argument("--lookahead", type=int, default=2)
    parser.add_argument("--size", help="HxW for a fixed size; dynamic without it")
    parser.add_argument("--dtype", choices=("fp32", "fp16", "bf16"), default="fp32")
    parser.add_argument("--opset", type=int, default=19)
    parser.add_argument(
        "--warp",
        choices=("grid_sample", "lookup"),
        default="grid_sample",
        help="how the states are moved. grid_sample is much faster in TensorRT; use "
        "lookup if something other than --dtype or Vapourkit lowers the precision",
    )
    parser.add_argument(
        "--slider-values",
        type=float,
        nargs=len(SLIDERS),
        metavar=("NOISE_REMOVAL", "SHARPNESS", "DETAIL"),
        help="fix the sliders to these values, for a player that can't set them",
    )
    parser.add_argument("--out", type=Path, help="default: onnx/<name>_stream_...onnx")
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.opt).read_text(encoding="utf-8"))
    weights = args.weights or (config.get("path") or {}).get("pretrain_network_g")
    if not weights:
        print("No weights given: exporting a randomly initialized network")
    net = load_net(config, weights)
    size = None
    if args.size:
        h, w = args.size.lower().split("x")
        size = (int(h), int(w))
    if args.dtype == "fp16" and size is None:
        parser.error("--dtype fp16 needs a fixed --size, such as --size 480x640")
    out = args.out or ROOT / "onnx" / (
        f"{config['name']}_stream_n{args.frames}_k{args.lookahead}_{args.dtype}.onnx"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    fast_warp = args.warp == "grid_sample"
    if args.slider_values:
        if net.sliders is None:
            parser.error("--slider-values: this model has no sliders")
        net.slider_values = tuple(args.slider_values)
    fixed = args.slider_values is not None
    export_stream(
        net, out, args.frames, args.lookahead, size, args.opset, fast_warp, fixed
    )
    if args.dtype != "fp32":
        from convert_to_onnx import convert_onnx_to_low_precision, ort_basic_optimize
        from traiNNer.utils.logger import get_root_logger

        # Fewer nodes first: the converter's time grows with their number squared.
        ort_basic_optimize(str(out), get_root_logger())
        # ONNX has bf16 convolutions from opset 22 on; below it they all stay fp32.
        opset = max(args.opset, 22) if args.dtype == "bf16" else args.opset
        graph = onnx.load(str(out))
        keep = coordinate_nodes(graph)
        if args.dtype == "bf16":
            keep += picture_nodes(graph)
        model = convert_onnx_to_low_precision(
            str(out),
            False,  # depthwise convolutions too: faster in TensorRT, equally exact
            args.dtype,
            opset,
            nodes_to_exclude=keep,
            ops_to_exclude=["GridSample"],
        )
        onnx.save(model, str(out))
    # For the host: the spatial multiple and the scale (Vapourkit reads both), and
    # channel counts that the tracer left open
    graph = onnx.load(str(out))
    counts = (net.num_in_ch * args.frames, net.stream_state_ch)
    for value, count in zip(graph.graph.output, counts, strict=True):
        dims = value.type.tensor_type.shape.dim
        dims[0].dim_value, dims[1].dim_value = 1, count
    props = {"spatialMultiple": str(net.align), "scale": str(net.upscale)}
    if net.sliders is not None and not fixed:
        props["sliders"] = ",".join(SLIDERS)
    onnx.helper.set_model_props(graph, props)
    onnx.save(graph, str(out))
    onnx.checker.check_model(str(out))
    print(f"Saved {out.absolute()}")
    print(f"Spatial multiple: {net.align}, state channels: {net.stream_state_ch}")


if __name__ == "__main__":
    main()
