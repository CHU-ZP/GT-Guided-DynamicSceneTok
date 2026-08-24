# GT-guided DynamicSceneTok

## Experiments

The PhysInOne track contains four controlled experiments:

| Experiment | Physical time | Region loss | Token representation |
| --- | --- | --- | --- |
| `physinone_scenetok_base` | no | no | 1024 monolithic tokens |
| `time_scenetok_physinone` | encoder and renderer | no | 1024 monolithic tokens |
| `time_scenetok_region_loss_physinone` | encoder and renderer | yes | 1024 monolithic tokens |
| `gt_guided_dynamic_scenetok_physinone` | dynamic branch and renderer | yes | 768 static + 4 x 64 dynamic tokens |

The last two experiments use identical foreground/background loss weights. All
four use the same total token budget, data sampling, renderer, pretrained
compressor, optimizer, and training schedule.

## Representation

GT-guided DynamicSceneTok splits context features before token compression:

```text
RGB + camera + scene time + GT motion mask
                 |
       +---------+---------+
       |                   |
  background            foreground
       |                   |
  768 shared          4 x 64 per-time
  static tokens       dynamic tokens
       |                   |
       +---------+---------+
                 |
       target camera + target time
                 |
              renderer
```

For context feature `F` and ground-truth motion mask `M`:

```text
F_static  = (1 - M) * F
F_dynamic = M * F
```

The static branch aggregates all context views. The dynamic branch groups views
at four physical timestamps and reuses 64 dynamic query templates for every
group. Concatenating 768 static tokens and 256 dynamic tokens preserves the
1024-token budget.

`scene_time` denotes physical sequence time and is independent of the diffusion
noise `timestep`.

## Training objective

The matched region-loss baseline and GT-guided model use foreground/background
balanced flow matching with weights configured by `model.region_loss`.

The GT-guided model additionally uses:

- static-token consistency across disjoint time subsets;
- second-order temporal smoothness on dynamic tokens;
- dynamic-token dropout.

When dynamic tokens are dropped, foreground flow loss is omitted for those
samples so the model is not penalized for unavailable dynamic state.

## Metrics

Validation and test report full-frame PSNR, SSIM, and LPIPS. When target motion
masks are available they also report:

- `psnr_fg` and `psnr_bg`;
- `lpips_fg` and `lpips_bg`.

Region LPIPS masks both prediction and target before applying LPIPS. Empty
regions are excluded from the corresponding average.

## PhysInOne data contract

The default sample contains four timestamps and four fixed cameras per
timestamp. The target contains 32 RGB frames from a held-out fixed camera.

Each context and target dictionary contains:

```text
latent          [view, 3, H, W]
extrinsics      [view, 4, 4]
intrinsics      [view, 3, 3]
gt_motion_mask  [view, 1, H, W]
scene_time      [view]
time_index      [view]
camera_index    [view]
frame_index     [view]
```

PhysInOne segmentation IDs 128--255 are treated as dynamic. Context masks are
required by GT-guided DynamicSceneTok. Target masks supervise region loss and
are used for region metrics. Train, validation, and test assets must be split by
scene.

## Training

```bash
bash scripts/train.sh scenetok physinone_scenetok_base \
  dataset.root=/path/to/PhysInOne

bash scripts/train.sh scenetok time_scenetok_physinone \
  dataset.root=/path/to/PhysInOne

bash scripts/train.sh scenetok time_scenetok_region_loss_physinone \
  dataset.root=/path/to/PhysInOne

bash scripts/train.sh scenetok gt_guided_dynamic_scenetok_physinone \
  dataset.root=/path/to/PhysInOne
```

All configurations expect `checkpoints/va-videodc_re10k.ckpt` and the
autoencoder assets referenced by the base configuration.

## Verification

```bash
uv run --locked pytest -q tests
```

Before long training, verify one real dataset batch, one GPU forward/backward
pass, checkpoint resume, and a one-scene overfit run.
