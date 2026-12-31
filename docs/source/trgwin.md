# TRGWIN

TRGWIN is a recurrent video network. A light cell runs along time in both directions and carries a state from frame to frame, and the heavy trunk runs once per restored frame. The state is moved along the motion with cubic sampling, because it is resampled at every frame: four bilinear steps would leave about a third of the fine detail, four cubic ones leave about 90%. It has its own optical flow network, LRFlow, made for degraded frames.

The trunk works on blocks of 4x4 pixels at 1x and 2x2 at 2x, which is too coarse to keep small details or to line them up between frames. Two parts outside the trunk do that:

- **Full-size path:** the restored frame also runs through layers at full and half size, around the trunk. The trunk's result joins them again on the way out, so thin lines and texture don't have to fit through the trunk's blocks. On the way out, the path also reads the two neighbouring frames and their memories, moved into place, and adds what they show more clearly.
- **Pixel memory:** 8 channels of the state hold a picture rather than features. For every pixel, the network decides how much of the arriving memory to keep and how much to take from the current frame. A detail that only one frame shows clearly can so be used several frames later.

Trunk and full-size path are those of GWIN, a network for single images (`type: gwin`, or `gwin_l` with nearly twice the depth). Every block has window attention with narrow queries and keys, followed by two gated convolutions. In a comparison on single frames (1x, two datasets, 60,000 steps), GWIN was 0.8 dB (cartoon) and 0.3 dB (anime film) better than FDAT's blocks without the full-size path, and 1.5 times as fast in TensorRT at bf16. Most of the quality comes from the path, and most of the speed from the blocks. It has not been compared on clean photos yet.

One set of weights runs in three ways:

| Mode | Input and output | Use |
|---|---|---|
| Window (`output: center`) | an odd number of frames in, the middle one out | the same training data and the same kind of ONNX file as TFDATv2 |
| Sequence (`output: sequence`) | a clip in, every frame out | training with a carried state; needs HR for every output frame and a trainer that carries the state |
| Stream (ONNX only) | new frames and a state in, restored frames and a state out | the cheapest way to restore a video; needs a player that feeds the state back |

Multiply-adds per restored 640x480 frame at the default size, in billions (convolutions and matrix products):

| | 1x | 2x |
|---|---|---|
| TFDATv2, 9 frames | 219 | 648 |
| TRGWIN window, 9 frames | 317 | 846 |
| TRGWIN stream, 4 frames per call, 2 read ahead | 162 | 517 |

So a window costs 30 to 45% more than TFDATv2, and a stream 20 to 26% less. The time on a GPU differs, see [Export](#export).

## Train

1. Train the flow network first. A large flow network sees your clean frames, and LRFlow learns to find the same motion in the degraded ones:

   ```bash
   python scripts/training/train_lrflow.py --hr data/clips/hr --lr data/clips/lr --scale 2 --out lrflow.safetensors
   ```

   Leave out `--lr` to have the clean frames degraded for you. `--hr` needs consecutive frames; single stills also work, with synthetic motion only.
2. Put the flow weights into a starting checkpoint:

   ```bash
   python scripts/training/train_lrflow.py --merge lrflow.safetensors --out trgwin_init.safetensors
   ```
   Add `--base my_model.safetensors` to start from a TRGWIN or GWIN model you already have. A GWIN model gives the video network a trained trunk, so it only has to learn what the neighbouring frames add.
3. Create a config with `python train.py --new trgwin --scale 2 --name 2x_my_model`. Set `pretrain_network_g` to the new checkpoint, `strict_load_g: false`, and `train_flow: false` in `network_g`. The rest works as for TFDATv2.

You can skip steps 1 and 2 and leave `train_flow: true`. The flow then learns from the LR frames alone, which is less accurate.

Optional settings in `network_g`:

- **`train_lookahead: [2, 4]`** makes window training resemble a stream. A window sees as many frames ahead as back. A stream sees fewer, and not the same number for every frame: with 4 frames per call and 2 read ahead, the first frame of a call sees 5 frames ahead and the last one sees 2. With this setting, every training sample gets a random look-ahead in the given range. The upper number can be at most half of `clip_size`, rounded down. Start the range at 0 if your videos have many scene cuts: the network treats past and future alike, so a sample without frames ahead also teaches the first frame after a cut. Validation and export are unaffected.
- **`grad_frames: 4`** goes with `train_lookahead`. Only this many past frames are trained through; the ones before them only build up the state, which saves memory. It matters from a `clip_size` of 11 on.
- **`encoder_groups: 1`** runs the first of the trunk's `num_groups` groups on every frame before frames are combined, so the network combines cleaner features. The number of weights stays the same. A stream costs about 6% more, but a 9-frame window costs about 452 instead of 317 billion multiply-adds at 1x, and 1384 instead of 846 at 2x. Whether it improves the picture has not been tested. Choose it before training: a model must run with the value it was trained with.
- **`hr_refine_blocks: 3`** adds two more blocks at full output size, at the end of the full-size path. A 9-frame window costs 329 instead of 317 billion multiply-adds at 1x, and 892 instead of 846 at 2x.
- **`deghost: true`** is for footage with ghosting, where a faint share of the previous frame is left in the next one. TRGWIN normally only sees its neighbours moved along with the picture, and there a ghost no longer lines up with the frame it came from. With this option it also sees them unmoved, and can subtract the ghost directly. It costs almost nothing. The training clips have to contain ghosting, at least a third of them.
- **`sliders: true`** lets you adjust the finished model, see [Sliders](#sliders).
- **`smooth_joins: true`** goes for the cause of the faint grid at 1x and 2x: it blends the borders of the trunk's blocks where they are unpacked to pixels. It adds no weights, so older weights load, but the picture is softer until they are trained further with it. In one 2x GAN stage of 2,000 steps the sharpness came back completely and the grid was about half as strong as without it. `passes: 2` still removes more.
- **`passes: 2`** removes most of the faint grid that the trunk draws by itself. At 2x these are fine lines every 4 pixels, which get stronger in a GAN stage. Every picture is restored twice, the second time moved by half a block, and both are averaged. It takes twice the time, needs no training, and works for validation, windows and streams. `grid_loss_weight: 1` under `train` weakens the grid itself: in one 2x GAN stage by about a third. The two can be combined.
- **`num_groups: 7`** makes the trunk nearly twice as deep (28 instead of 16 blocks). On single frames it was about 0.3 dB (cartoon) and 0.15 dB (anime film) better, and ran at 60% of the speed.
- **`detail_ch: 32`, `mid_dim: 64`** are the widths of the full-size path at full and at half size.
- **`memory_ch: 0`** leaves out the pixel memory, and **`local_kernel: 3`** makes the trunk's large filters as small as the others. They are there to measure what each part is worth.

## Sliders

With `sliders: true`, one model covers a range of looks, and the player or the export sets them:

| Slider | Range | At 0 | At 1 (normal) |
|---|---|---|---|
| noise removal | 0 to 1 | the LR's noise stays in the picture | all noise is removed |
| sharpness | 0 to 1.5 | a soft picture | as sharp as the HR; above 1 sharper than it |
| detail | 0 to 1 | without the texture of the GAN stage | with all of it |

They work on the restoring step only, not on what is carried from frame to frame, so they can change in the middle of a video. They cost next to no speed.

**Training:** nothing else has to be prepared. Half of the training clips keep the normal value of a slider, the other half get a random one and an HR changed to match it. The HR files stay as they are.

- An existing TRGWIN can get sliders: set `sliders: true` and `strict_load_g: false`, and train on. It starts as the same model.
- Detail only learns something in a GAN stage. It scales the losses in `detail_losses`, by default the GAN loss. Use `detail_losses: [ganloss, perceptualloss]` for a stronger effect.
- Noise removal needs to know the noise in the LR, which is estimated by comparing LR and HR. This works well for blur and noise. On heavily damaged tape, a part of the other damage counts as noise, and comes back at low settings too.
- `use_moa` and `eco` can't be combined with sliders, because they mix HRs.

```yaml
network_g:
  type: trgwin
  sliders: true
  slider_values: [1, 1, 1]  # noise removal, sharpness, detail: used for validation and window exports

train:
  sliders:
    change_prob: 0.5
    max_sharpness: 1.5
    detail_losses: [ganloss]
```

**Export:** [Hooking up the TRGWIN sliders](trgwin_sliders.md) has the details for players and scripts. A stream gets a third input `sliders`, which a player can change while it plays. `--slider-values 0.8 1.2 1` fixes them instead. A window export has only one input, so it always uses the `slider_values` of its config.

## Export

**Window:** `convert_to_onnx.py`, as for TFDATv2. Frame sizes must be a multiple of 32 at 1x and of 16 at 2x and 4x. For Vapourkit, put a file named `<model>.onnx.contract.json` next to the model, with the multiple and the scale in it: `{"spatialMultiple": 16, "scale": 2}`.

**Stream:** the normal way to play a trained model. It needs a player that carries the state from call to call. Vapourkit does this from the version after 2.2.0 on, with TensorRT.

```bash
python scripts/onnx/export_trgwin_stream.py -opt options/onnx/TRGWIN/my.yml --frames 4 --lookahead 2
```

Import the fp32 file into Vapourkit and choose BF16 or FP16 there. No `.contract.json` is needed, as the file itself holds the multiple and the scale. For another player, the head of the script describes the inputs and outputs.

By default the stream moves its states with `GridSample`, which TensorRT runs about ten times as fast as the lookup that training and the window export use. The pictures are the same. Its coordinates must stay fp32, though: a converter that turns them into bf16 or fp16 shifts the picture by several pixels. Vapourkit's builder and `--dtype` keep them. For any other converter, and for DirectML, export with `--warp lookup`.

**Speed** in TensorRT, BF16, at 672x448 and 1x, on an RTX 5080:

| | per output frame |
|---|---|
| stream, 4 frames per call, 2 ahead | 13 ms (`--warp lookup`: 20 ms) |
| window of 9 frames | 37 ms (26 ms with `GridSample`) |
| for comparison: TFDATv2, 9 frames | 13 ms |

**Precision and opset:**

- **DirectML:** use `opset: 19` for fp32. At opset 20, ONNX Runtime runs `Gelu` on the CPU, once per block, which is slow. DirectML has no bf16.
- **bf16:** ONNX has bf16 convolutions from opset 22 on. Below it, the converter keeps every convolution in fp32. The stream exporter takes care of this. `convert_to_onnx.py` stops at opset 20, so export fp32 there and let the player convert it.
- **fp16:** works with a dynamic or a fixed frame size.
