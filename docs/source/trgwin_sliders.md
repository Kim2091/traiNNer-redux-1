# Hooking up the TRGWIN sliders

This page is for anyone who adds the sliders of a TRGWIN model to a player or a script. How to train a model with sliders is on the [TRGWIN page](trgwin.md#sliders).

## The three values

They always come in this order, as 32-bit floats:

| Position | Name | Range | Normal | Low end | High end |
|---|---|---|---|---|---|
| 0 | `noise_removal` | 0 to 1 | 1 | the noise stays | all noise is removed |
| 1 | `sharpness` | 0 to 1.5 | 1 | soft | sharper than the training HR |
| 2 | `detail` | 0 to 1 | 1 | no texture from the GAN stage | all of it |

- Start every slider at 1. That is the look the model was mainly trained for.
- Clamp to the range. The model has never seen values outside of it. If it was trained with another `max_sharpness`, that is the upper end for sharpness.
- `detail` does nothing in a model without a GAN stage.
- Pass the values as they are. Don't scale them to 0 to 255 or to percent.

## Which export to use

| Export | Can the values change while it plays? | How |
|---|---|---|
| Stream | yes | a third input, `sliders` |
| Stream with `--slider-values` | no | the values are built in, and there is no third input |
| Window (`convert_to_onnx.py`) | no | `slider_values` in `network_g` are built in |

```bash
# adjustable
python scripts/onnx/export_trgwin_stream.py -opt options/onnx/TRGWIN/my.yml --frames 4 --lookahead 2

# fixed, for a player without support for sliders
python scripts/onnx/export_trgwin_stream.py -opt options/onnx/TRGWIN/my.yml --frames 4 --lookahead 2 --slider-values 0.8 1.2 1
```

The `network_g` of the config needs `sliders: true`, as in training.

## Inputs and outputs of the stream

`N` is `--frames`, `K` is `--lookahead`, and `S` is the number of state channels in the file.

| Name | Shape | Content |
|---|---|---|
| `frames` (in) | `1, 3 * (1 + N + K), H, W` | RGB, 0 to 1: the last frame of the previous call, the N frames to restore, K frames after them |
| `state` (in) | `1, S, H, W` | the previous call's `state_out`; all zeros at the start, after a jump and at a scene cut |
| `sliders` (in) | `1, 3` | the three values |
| `output` | `1, 3 * N, H * scale, W * scale` | the restored frames |
| `state_out` | `1, S, H, W` | for the next call |

`H` and `W` must be multiples of the `spatialMultiple` in the file's metadata. Pad the frames and crop the result.

Find inputs by name, not by position. To see whether a model has sliders, look for an input named `sliders`. The metadata entry `sliders` lists their names in order: `noise_removal,sharpness,detail`.

## Example with ONNX Runtime

```python
import numpy as np
import onnxruntime as ort

FRAMES, LOOKAHEAD = 4, 2  # as in the export

session = ort.InferenceSession("model.onnx", providers=["CPUExecutionProvider"])
inputs = {i.name: i for i in session.get_inputs()}
has_sliders = "sliders" in inputs


def restore(video, get_sliders):
    """video: (T, 3, H, W), RGB, float32, 0 to 1. get_sliders() returns the current
    (noise removal, sharpness, detail)."""
    total, _, h, w = video.shape
    state = None
    for start in range(0, total, FRAMES):
        # one frame before, FRAMES to restore, LOOKAHEAD after; the ends repeat
        index = np.arange(start - 1, start + FRAMES + LOOKAHEAD).clip(0, total - 1)
        frames = video[index].reshape(1, -1, h, w)
        if state is None:
            channels = session.get_outputs()[1].shape[1]
            state = np.zeros((1, channels, h, w), np.float32)
        feed = {"frames": frames, "state": state}
        if has_sliders:
            values = np.clip(get_sliders(), 0, (1, 1.5, 1))
            feed["sliders"] = np.asarray([values], np.float32)
        output, state = session.run(["output", "state_out"], feed)
        restored = output.reshape(FRAMES, 3, *output.shape[2:])
        yield from restored[: total - start]
```

## In a player

- **Read the values once per call.** One call restores N frames, and all of them get the same values.
- **Moving a slider needs no reset.** The state doesn't depend on the values. Keep it, and the next call shows the new look.
- **Redo the picture on screen from the same state.** While paused, run the last call again with its own `frames` and `state` and the new values. Keep a copy of that `state` for this, and drop the second `state_out`, which is the same.
- **Throw away finished frames.** Frames restored ahead of time, and any cache of output frames, still have the old look.
- **The engine stays the same.** The values are data and not part of the graph's shape. Don't rebuild a TensorRT engine for them, and leave them out of its cache name. With `--slider-values` they are part of the model, and need an engine each.
- **Models without sliders** have only two inputs. Hide the controls for them.

## In PyTorch

```python
values = torch.tensor([[0.8, 1.2, 1.0]])  # one row for all clips, or one per clip

restored = net(clip, sliders=values)  # window or sequence
frames, state = net.forward_stream(clip, state, lookahead=2, sliders=values)  # stream
```

Without `sliders`, the network uses its `slider_values`. Passing values to a network that has none is an error.
