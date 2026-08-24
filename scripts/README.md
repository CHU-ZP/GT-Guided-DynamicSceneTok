# Script entry points

The shell utilities are grouped by purpose and share environment-based runtime
configuration instead of maintaining one copy per model or dataset.

## Environment

The repository uses the checked-in `uv.lock` as its only dependency lockfile:

```bash
uv sync --locked
```

The scripts below execute Python through `uv run --locked`, so they always use
the project environment rather than relying on a manually activated
environment.

PyTorch SDPA is the default attention backend. On CUDA development nodes with
`nvcc`, enable the optional FlashAttention package with:

```bash
USE_FLASH_ATTN=1 bash scripts/train.sh scenetok <experiment>
```

## Local training

```bash
bash scripts/train.sh scenetok <experiment> [hydra overrides...]
bash scripts/train.sh scenegen <experiment> [hydra overrides...]
```

For example:

```bash
DEVICES=2 bash scripts/train.sh scenetok time_scenetok_physinone
```

Set `LOGGER_ACTIVATED=0` to disable SceneTok TensorBoard logging or
`WANDB_ACTIVATED=0` to disable SceneGen Weights & Biases logging.

## SLURM training

```bash
bash scripts/submit_slurm.sh scenetok <experiment> [hydra overrides...]
bash scripts/submit_slurm.sh scenegen <experiment> [hydra overrides...]
```

Cluster settings such as `SLURM_PARTITION`, `GPUS`, `CPUS`, and `NUM_NODES` can
be supplied as environment variables. Compute nodes must have `uv` available;
`UV_BIN` can point to a specific executable. Set `DRY_RUN=1` to inspect the
generated job file without calling `sbatch`.

## Dataset preprocessing

```bash
bash scripts/preprocess_dataset.sh <re10k|dl3dv> \
  <vavae|videodc|wan> <data-root> <output-dir> [hydra overrides...]
```

This replaces the former per-dataset and per-encoder conversion wrappers. It
still submits the same train/test and horizontal-flip variants used by the
original SceneTok pipeline.
