# Dynamic SceneTok

## 环境

要求：Linux、Python 3.11、CUDA 12.1 兼容驱动。

```bash
uv sync --locked
```

需要 FlashAttention 时：

```bash
uv sync --locked --extra flash-attn
```

## 数据与权重

将预训练权重放入 `checkpoints/`。数据路径通过 Hydra 参数传入，例如：

```bash
dataset.root=/path/to/dataset
```

PhysInOne 数据的目录要求见 [docs/DYNAMIC_SCENETOK.md](docs/DYNAMIC_SCENETOK.md)。

## 训练

SceneTok：

```bash
bash scripts/train.sh scenetok <experiment> [Hydra 参数...]
```

示例：

```bash
bash scripts/train.sh scenetok time_scenetok_physinone \
  dataset.root=/path/to/PhysInOne

bash scripts/train.sh scenetok time_scenetok_region_loss_physinone \
  dataset.root=/path/to/PhysInOne

bash scripts/train.sh scenetok gt_guided_dynamic_scenetok_physinone \
  dataset.root=/path/to/PhysInOne
```

SceneGen：

```bash
bash scripts/train.sh scenegen <experiment> [Hydra 参数...]
```

多 GPU 示例：

```bash
DEVICES=4 NUM_NODES=1 bash scripts/train.sh scenetok <experiment>
```

## 测试与推理

```bash
uv run --locked python -m src.main \
  +experiment=<experiment> \
  mode=test \
  dataset.root=/path/to/dataset \
  checkpointing.load=/path/to/model.ckpt \
  logger.activated=false
```

SceneGen 使用 `src.main_scene`，并将最后一项改为 `wandb.activated=false`。

## 数据预处理

```bash
bash scripts/preprocess_dataset.sh \
  <re10k|dl3dv> \
  <vavae|videodc|wan> \
  <data-root> \
  <output-dir>
```

## SLURM

```bash
bash scripts/submit_slurm.sh scenetok <experiment> [Hydra 参数...]
bash scripts/submit_slurm.sh scenegen <experiment> [Hydra 参数...]
```

设置 `DRY_RUN=1` 可只生成任务脚本。

## 检查

```bash
uv lock --check
uv run --locked ruff check
uv run --locked pytest -q
bash -n scripts/*.sh
```
