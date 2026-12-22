# TFDATv3

TFDATv3 is a recurrent video network. A light cell runs along time in both directions and carries a state from frame to frame, and the heavy trunk runs once per restored frame. The state is moved along the motion with cubic sampling, because it is resampled at every frame: four bilinear steps would leave about a third of the fine detail, four cubic ones leave about 90%. It has its own optical flow network, LRFlow, made for degraded frames.

The trunk works on blocks of 4x4 pixels at 1x and 2x2 at 2x, which is too coarse to keep small details or to line them up between frames. Two parts outside the trunk do that:

- **Full-size path:** the restored frame also runs through layers at full and half size, around the trunk. The trunk's result joins them again on the way out, so thin lines and texture don't have to fit through the trunk's blocks. On the way out, the path also reads the two neighbouring frames and their memories, moved into place, and adds what they show more clearly.
- **Pixel memory:** 8 channels of the state hold a picture rather than features. For every pixel, the network decides how much of the arriving memory to keep and how much to take from the current frame. A detail that only one frame shows clearly can so be used several frames later.

The trunk's blocks are leaner than FDAT's: every block has window attention with narrow queries and keys, followed by two gated convolutions. In a comparison on single frames (1x, two datasets, 60,000 steps), the new blocks and the full-size path together were 0.8 dB (cartoon) and 0.3 dB (anime film) better than FDAT's blocks without the path, and 1.5 times as fast in TensorRT at bf16. Most of the quality comes from the path, and most of the speed from the blocks.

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
| TFDATv3 window, 9 frames | 317 | 846 |
| TFDATv3 stream, 4 frames per call, 2 read ahead | 162 | 517 |

So a window costs 30 to 45% more than TFDATv2, and a stream 20 to 26% less.

## Train

1. Train the flow network first. A large flow network sees your clean frames, and LRFlow learns to find the same motion in the degraded ones:

   ```bash
   python scripts/training/train_lrflow.py --hr data/clips/hr --lr data/clips/lr --scale 2 --out lrflow.safetensors
   ```

   Leave out `--lr` to have the clean frames degraded for you. `--hr` needs consecutive frames; single stills also work, with synthetic motion only.
2. Put the flow weights into a starting checkpoint:

   ```bash
   python scripts/training/train_lrflow.py --merge lrflow.safetensors --out v3_init.safetensors
   ```
   Add `--base my_v3.safetensors` to continue from a TFDATv3 model you already have. A TFDATv2 model only works as a base with TFDATv2's trunk (see `blocks` below).
3. Create a config with `python train.py --new tfdatv3 --scale 2 --name 2x_my_model`. Set `pretrain_network_g` to the new checkpoint, `strict_load_g: false`, and `train_flow: false` in `network_g`. The rest works as for TFDATv2.

You can skip steps 1 and 2 and leave `train_flow: true`. The flow then learns from the LR frames alone, which is less accurate.

Optional settings in `network_g`:

- **`train_lookahead: [2, 4]`** makes window training resemble a stream. A window sees as many frames ahead as back. A stream sees fewer, and not the same number for every frame: with 4 frames per call and 2 read ahead, the first frame of a call sees 5 frames ahead and the last one sees 2. With this setting, every training sample gets a random look-ahead in the given range. The upper number can be at most half of `clip_size`, rounded down. Start the range at 0 if your videos have many scene cuts: the network treats past and future alike, so a sample without frames ahead also teaches the first frame after a cut. Validation and export are unaffected.
- **`grad_frames: 4`** goes with `train_lookahead`. Only this many past frames are trained through; the ones before them only build up the state, which saves memory. It matters from a `clip_size` of 11 on.
- **`encoder_groups: 1`** runs the first of the trunk's `num_groups` groups on every frame before frames are combined, so the network combines cleaner features. The number of weights stays the same. A stream costs about 6% more, but a 9-frame window costs about 452 instead of 317 billion multiply-adds at 1x, and 1384 instead of 846 at 2x. Whether it improves the picture has not been tested. Choose it before training: a model must run with the value it was trained with.
- **`hr_refine_blocks: 3`** adds two more blocks at full output size, at the end of the full-size path. A 9-frame window costs 329 instead of 317 billion multiply-adds at 1x, and 892 instead of 846 at 2x.
- **`num_groups: 7`** makes the trunk nearly twice as deep (28 instead of 16 blocks). On single frames it was about 0.3 dB (cartoon) and 0.15 dB (anime film) better, and ran at 60% of the speed.
- **`detail_ch: 32`, `mid_dim: 64`** are the widths of the full-size path at full and at half size.
- **`blocks: fdat`** brings back FDAT's blocks, and **`full_size_path: false`** leaves out the full-size path. Use both to start from a TFDATv2 model: merge it with `--base tfdatv2.safetensors` in step 2. The first pictures then look worse than the input, because TFDATv2's trunk was trained behind its own fusion module and has to adapt first. In this layout, `detail_ch` is the width of a small detail stage behind the trunk, and 0 leaves it out.
- **`memory_ch: 0`** leaves out the pixel memory, and **`local_kernel: 3`** makes the trunk's local filters as small as TFDATv2's. They are there to measure what each part is worth.

## Export

**Window:** `convert_to_onnx.py`, as for TFDATv2. Frame sizes must be a multiple of 32 at 1x and of 16 at 2x and 4x. For Vapourkit, put a file named `<model>.onnx.contract.json` next to the model, with the multiple and the scale in it: `{"spatialMultiple": 16, "scale": 2}`.

**Stream:**

```bash
python scripts/onnx/export_tfdatv3_stream.py -opt options/onnx/TFDATv3/my.yml --frames 4 --lookahead 2
```

The head of the script describes the inputs and outputs.

**Precision and opset:**

- **DirectML:** use `opset: 19` for fp32. At opset 20, ONNX Runtime runs `Gelu` on the CPU, once per block, which is slow. DirectML has no bf16.
- **bf16:** ONNX has bf16 convolutions from opset 22 on. Below it, the converter keeps every convolution in fp32. The stream exporter takes care of this. `convert_to_onnx.py` stops at opset 20, so export fp32 there and let the player convert it.
- **fp16:** works with a dynamic or a fixed frame size.
