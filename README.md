# GT-Guided DynamicSceneTok

## Attribution

This repository is based on and extends the official
[SceneTok](https://github.com/mohammadasim98/scenetok) implementation by
Mohammad Asim, Christopher Wewer, and Jan Eric Lenssen. Please cite the
[original SceneTok paper](https://openaccess.thecvf.com/content/CVPR2026/html/Asim_SceneTok_A_Compressed_Diffusable_Token_Space_for_3D_Scenes_CVPR_2026_paper.html)
when using this project.

## Environment

Requirements: Linux, Python 3.11, and a CUDA 12.1-compatible driver.

```bash
uv sync --locked
```

To install FlashAttention:

```bash
uv sync --locked --extra flash-attn
```

## Data and checkpoints

Place pretrained weights in `checkpoints/`. Pass dataset paths through Hydra:

```bash
dataset.root=/path/to/dataset
```

See [docs/DYNAMIC_SCENETOK.md](docs/DYNAMIC_SCENETOK.md) for the PhysInOne
directory layout.

## Training

SceneTok:

```bash
bash scripts/train.sh scenetok <experiment> [Hydra overrides...]
```

PhysInOne experiments:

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

SceneGen:

```bash
bash scripts/train.sh scenegen <experiment> [Hydra overrides...]
```

Multi-GPU example:

```bash
DEVICES=4 NUM_NODES=1 bash scripts/train.sh scenetok <experiment>
```

## Testing and inference

```bash
uv run --locked python -m src.main \
  +experiment=<experiment> \
  mode=test \
  dataset.root=/path/to/dataset \
  checkpointing.load=/path/to/model.ckpt \
  logger.activated=false
```

For SceneGen, use `src.main_scene` and replace the final override with
`wandb.activated=false`.

## Preprocessing

```bash
bash scripts/preprocess_dataset.sh \
  <re10k|dl3dv> \
  <vavae|videodc|wan> \
  <data-root> \
  <output-dir>
```

## SLURM

```bash
bash scripts/submit_slurm.sh scenetok <experiment> [Hydra overrides...]
bash scripts/submit_slurm.sh scenegen <experiment> [Hydra overrides...]
```

Set `DRY_RUN=1` to generate the job script without submitting it.

## Checks

```bash
uv lock --check
uv run --locked ruff check
uv run --locked pytest -q
bash -n scripts/*.sh
```

## Citation

```bibtex
@inproceedings{Asim_2026_CVPR,
  author    = {Asim, Mohammad and Wewer, Christopher and Lenssen, Jan Eric},
  title     = {SceneTok: A Compressed, Diffusable Token Space for 3D Scenes},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  month     = {June},
  year      = {2026},
  pages     = {5870--5880}
}
```
