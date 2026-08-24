#!/usr/bin/env bash

set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  bash scripts/submit_slurm.sh <scenetok|scenegen> <experiment> [hydra overrides...]

Common environment overrides:
  PROJECT_ROOT        Project directory (default: detected automatically)
  UV_BIN              uv executable (default: uv)
  SLURM_PARTITION     Partition (default: gpu24)
  SLURM_TIME          Wall time (default: 00-02:15:00)
  ARRAY_TASKS         Sequential array tasks (default: 100)
  TASK_STEPS          Training steps per task (default: 30000)
  GPUS                 GPUs per node (default: 4 SceneTok, 8 SceneGen)
  CPUS                 CPUs per task (default: 30 SceneTok, 16 SceneGen)
  NUM_NODES            Number of nodes (default: 1)
  MEMORY_PER_GPU       Memory requested per GPU (default: 128G)
  USE_FLASH_ATTN       Use the optional FlashAttention extra (default: 0)
  DRY_RUN              Set to 1 to generate the job without submitting it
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
        default_gpus=4
        default_cpus=30
        ;;
    scenegen)
        default_gpus=8
        default_cpus=16
        ;;
    *)
        echo "Unknown training target: ${target}" >&2
        usage >&2
        exit 2
        ;;
esac

if [[ ! ${experiment} =~ ^[A-Za-z0-9._-]+$ ]]; then
    echo "Experiment name contains unsupported characters: ${experiment}" >&2
    exit 2
fi

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
project_root=${PROJECT_ROOT:-$(cd -- "${script_dir}/.." && pwd)}
partition=${SLURM_PARTITION:-gpu24}
wall_time=${SLURM_TIME:-00-02:15:00}
array_tasks=${ARRAY_TASKS:-100}
task_steps=${TASK_STEPS:-30000}
gpus=${GPUS:-${default_gpus}}
cpus=${CPUS:-${default_cpus}}
num_nodes=${NUM_NODES:-1}
memory_per_gpu=${MEMORY_PER_GPU:-128G}
use_flash_attn=${USE_FLASH_ATTN:-0}
run_id=${RUN_ID:-$(date '+%Y-%m-%d_%H-%M-%S')}
job_dir=${JOB_DIR:-${project_root}/jobs/train}
log_dir=${JOB_LOG_DIR:-${project_root}/job_outputs/train}

uv_bin=${UV_BIN:-uv}
if ! uv_path=$(command -v "${uv_bin}"); then
    echo "uv was not found. Install it before submitting training." >&2
    exit 1
fi

for value in "${array_tasks}" "${task_steps}" "${gpus}" "${cpus}" "${num_nodes}"; do
    if [[ ! ${value} =~ ^[1-9][0-9]*$ ]]; then
        echo "Expected a positive integer, got: ${value}" >&2
        exit 2
    fi
done

if [[ ${use_flash_attn} != 0 && ${use_flash_attn} != 1 ]]; then
    echo "USE_FLASH_ATTN must be 0 or 1, got: ${use_flash_attn}" >&2
    exit 2
fi

if [[ ${DRY_RUN:-0} != 1 ]] && ! command -v sbatch >/dev/null 2>&1; then
    echo "sbatch was not found. Use DRY_RUN=1 to generate the job only." >&2
    exit 1
fi

mkdir -p "${job_dir}" "${log_dir}"

job_name="train_${target}_${experiment}"
job_script="${job_dir}/${job_name}.sh"
output_pattern="${log_dir}/${job_name}.o%A_%a"

train_command=(
    bash scripts/train.sh "${target}" "${experiment}"
    "trainer.task_steps=${task_steps}"
    "$@"
)
printf -v command_line '%q ' "${train_command[@]}"

{
    echo '#!/usr/bin/env bash'
    echo "#SBATCH --partition=${partition}"
    echo "#SBATCH --nodes=${num_nodes}"
    echo '#SBATCH --ntasks-per-node=1'
    echo "#SBATCH --cpus-per-task=${cpus}"
    echo "#SBATCH --gres=gpu:${gpus}"
    echo "#SBATCH --mem-per-gpu=${memory_per_gpu}"
    echo "#SBATCH --job-name=${job_name}"
    echo "#SBATCH --output=${output_pattern}"
    echo "#SBATCH --time=${wall_time}"
    echo '#SBATCH --signal=B:SIGTERM@120'
    echo "#SBATCH --array=1-${array_tasks}%1"
    echo
    echo 'set -euo pipefail'
    echo
    printf 'cd %q\n' "${project_root}"
    printf 'export UV_BIN=%q USE_FLASH_ATTN=%q NUM_WORKERS=%q DEVICES=%q NUM_NODES=%q RUN_ID=%q\n' \
        "${uv_path}" "${use_flash_attn}" "${cpus}" "${gpus}" "${num_nodes}" "${run_id}"
    echo "srun ${command_line}"
} > "${job_script}"

chmod +x "${job_script}"

if [[ ${DRY_RUN:-0} == 1 ]]; then
    echo "Generated ${job_script}"
else
    sbatch "${job_script}"
fi
