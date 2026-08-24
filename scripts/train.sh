#!/usr/bin/env bash

set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  bash scripts/train.sh <scenetok|scenegen> <experiment> [hydra overrides...]

Environment overrides:
  NUM_WORKERS       Training data-loader workers (default: 16)
  DEVICES           GPUs per node (default: 1)
  NUM_NODES         Number of nodes (default: 1)
  RUN_ID            Output directory suffix (default: current timestamp)
  VAL_BATCH_SIZE    Validation batch size (default: 8)
  CHECKPOINT_STEPS  Checkpoint interval (default: 1000)
  UV_BIN            uv executable (default: uv)
  USE_FLASH_ATTN     Install/use FlashAttention instead of SDPA (default: 0)
  LOGGER_ACTIVATED   Enable SceneTok TensorBoard logging (default: true)
  WANDB_ACTIVATED    Enable SceneGen W&B logging (default: true)
EOF
}

if (( $# < 2 )); then
    usage >&2
    exit 2
fi

target=$1
experiment=$2
shift 2

case "${target}" in
    scenetok)
        module=src.main
        ;;
    scenegen)
        module=src.main_scene
        ;;
    *)
        echo "Unknown training target: ${target}" >&2
        usage >&2
        exit 2
        ;;
esac

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
project_root=${PROJECT_ROOT:-$(cd -- "${script_dir}/.." && pwd)}

num_workers=${NUM_WORKERS:-16}
devices=${DEVICES:-1}
num_nodes=${NUM_NODES:-1}
run_id=${RUN_ID:-$(date '+%Y-%m-%d_%H-%M-%S')}
val_batch_size=${VAL_BATCH_SIZE:-8}
checkpoint_steps=${CHECKPOINT_STEPS:-1000}
uv_bin=${UV_BIN:-uv}
use_flash_attn=${USE_FLASH_ATTN:-0}

if ! command -v "${uv_bin}" >/dev/null 2>&1; then
    echo "uv was not found. Install it before running training." >&2
    exit 1
fi

if [[ ${use_flash_attn} != 0 && ${use_flash_attn} != 1 ]]; then
    echo "USE_FLASH_ATTN must be 0 or 1, got: ${use_flash_attn}" >&2
    exit 2
fi

cd "${project_root}"

uv_command=("${uv_bin}" run --locked)
if [[ ${use_flash_attn} == 1 ]]; then
    uv_command+=(--extra flash-attn)
fi

command=(
    "${uv_command[@]}" python -m "${module}"
    "+experiment=${experiment}"
    "data_loader.train.num_workers=${num_workers}"
    "data_loader.val.standard.batch_size=${val_batch_size}"
    "hydra.run.dir=./outputs/${experiment}/${run_id}"
    mode=train
    hydra.job.name=train
    "checkpointing.every_n_train_steps=${checkpoint_steps}"
    "trainer.devices=${devices}"
    "trainer.num_nodes=${num_nodes}"
)

if [[ ${target} == scenetok ]]; then
    command+=(
        trainer.val_check_interval=2000
        "logger.activated=${LOGGER_ACTIVATED:-true}"
    )
else
    command+=("wandb.activated=${WANDB_ACTIVATED:-true}")
fi

command+=("$@")
exec "${command[@]}"
