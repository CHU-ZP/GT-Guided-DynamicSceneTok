#!/usr/bin/env bash

set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  bash scripts/preprocess_dataset.sh <re10k|dl3dv> <vavae|videodc|wan> \
      <data-root> <output-dir> [hydra overrides...]

The script submits all train/test and flip variants needed by the original
SceneTok preprocessing pipeline.

Common environment overrides:
  PROJECT_ROOT       Project directory (default: detected automatically)
  UV_BIN             uv executable (default: uv)
  SLURM_PARTITION    Partition (default: gpu20)
  SLURM_TIME         Override the dataset/encoder-specific wall time
  CPUS                CPUs and dataset workers per task (default: 10)
  MEMORY              Memory per task (default: 125G)
  MAX_PARALLEL        Concurrent array jobs (default: 20)
  CHUNK_SIZE          Cases processed by each array job
  TRAIN_JOBS          Number of train array jobs
  TEST_JOBS           Number of test array jobs
  DL3DV_SUBSETS       Space-separated subsets (default: 1K ... 11K)
  DRY_RUN             Set to 1 to generate jobs without submitting them
EOF
}

if (( $# < 4 )); then
    usage >&2
    exit 2
fi

dataset=$1
encoder=$2
data_root=$3
output_dir=$4
shift 4
extra_overrides=("$@")

case "${encoder}" in
    va|vavae)
        encoder_config=va
        ;;
    videodc|wan)
        encoder_config=${encoder}
        ;;
    *)
        echo "Unknown latent encoder: ${encoder}" >&2
        usage >&2
        exit 2
        ;;
esac

case "${dataset}" in
    re10k)
        default_chunk_size=20
        default_train_jobs=301
        default_test_jobs=301
        default_wall_time=00-02:00:00
        ;;
    dl3dv)
        default_chunk_size=10
        default_train_jobs=101
        default_test_jobs=21
        if [[ ${encoder_config} == va ]]; then
            default_wall_time=00-01:00:00
        else
            default_wall_time=00-00:40:00
        fi
        ;;
    *)
        echo "Unknown dataset: ${dataset}" >&2
        usage >&2
        exit 2
        ;;
esac

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
project_root=${PROJECT_ROOT:-$(cd -- "${script_dir}/.." && pwd)}
partition=${SLURM_PARTITION:-gpu20}
wall_time=${SLURM_TIME:-${default_wall_time}}
cpus=${CPUS:-10}
memory=${MEMORY:-125G}
max_parallel=${MAX_PARALLEL:-20}
chunk_size=${CHUNK_SIZE:-${default_chunk_size}}
train_jobs=${TRAIN_JOBS:-${default_train_jobs}}
test_jobs=${TEST_JOBS:-${default_test_jobs}}
job_dir=${JOB_DIR:-${project_root}/jobs/preprocess}
log_dir=${JOB_LOG_DIR:-${project_root}/job_outputs/preprocess}
dataset_config="${encoder_config}_${dataset}"

uv_bin=${UV_BIN:-uv}
if ! uv_path=$(command -v "${uv_bin}"); then
    echo "uv was not found. Install it before submitting preprocessing." >&2
    exit 1
fi

for value in "${cpus}" "${max_parallel}" "${chunk_size}" "${train_jobs}" "${test_jobs}"; do
    if [[ ! ${value} =~ ^[1-9][0-9]*$ ]]; then
        echo "Expected a positive integer, got: ${value}" >&2
        exit 2
    fi
done

if [[ ${DRY_RUN:-0} != 1 ]] && ! command -v sbatch >/dev/null 2>&1; then
    echo "sbatch was not found. Use DRY_RUN=1 to generate jobs only." >&2
    exit 1
fi

mkdir -p "${job_dir}" "${log_dir}"

submit_job() {
    local stage=$1
    local flip=$2
    local subset=$3
    local job_count=$4
    local subset_label=${subset:-all}
    local job_name="pre_${dataset_config}_${stage}_${flip}_${subset_label}"
    local job_script="${job_dir}/${job_name}.sh"
    local output_pattern="${log_dir}/${job_name}.o%A_%a"
    local last_index=$((job_count - 1))
    local command_line
    local -a preprocess_command=(
        "${uv_path}" run --locked python -m src.scripts.preprocess_dataset
        "dataset=${dataset_config}"
        "dataset.data_root=${data_root}"
        "stage=${stage}"
        "output_dir=${output_dir}"
        "flip=${flip}"
        index=__SLURM_ARRAY_INDEX__
        "size=${chunk_size}"
    )

    if [[ -n ${subset} ]]; then
        preprocess_command+=("dataset.subset=${subset}" "dataset.num_workers=${cpus}")
    fi
    preprocess_command+=("${extra_overrides[@]}")
    printf -v command_line '%q ' "${preprocess_command[@]}"
    command_line=${command_line/__SLURM_ARRAY_INDEX__/'${SLURM_ARRAY_TASK_ID}'}

    {
        echo '#!/usr/bin/env bash'
        echo "#SBATCH --partition=${partition}"
        echo "#SBATCH --cpus-per-task=${cpus}"
        echo '#SBATCH --gres=gpu:1'
        echo "#SBATCH --mem=${memory}"
        echo "#SBATCH --job-name=${job_name}"
        echo "#SBATCH --output=${output_pattern}"
        echo "#SBATCH --time=${wall_time}"
        echo "#SBATCH --array=0-${last_index}%${max_parallel}"
        echo
        echo 'set -euo pipefail'
        echo
        printf 'cd %q\n' "${project_root}"
        echo "${command_line}"
    } > "${job_script}"

    chmod +x "${job_script}"
    if [[ ${DRY_RUN:-0} == 1 ]]; then
        echo "Generated ${job_script}"
    else
        sbatch "${job_script}"
    fi
}

if [[ ${dataset} == re10k ]]; then
    submit_job train false '' "${train_jobs}"
    submit_job train true '' "${train_jobs}"
    submit_job test false '' "${test_jobs}"
else
    read -r -a subsets <<< "${DL3DV_SUBSETS:-1K 2K 3K 4K 5K 6K 7K 8K 9K 10K 11K}"
    for flip in false true; do
        for subset in "${subsets[@]}"; do
            submit_job train "${flip}" "${subset}" "${train_jobs}"
        done
    done
    submit_job test false '' "${test_jobs}"
fi
