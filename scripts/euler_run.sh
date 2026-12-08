#!/bin/bash
#SBATCH --job-name=bs26
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=2G
#SBATCH --time=00:15:00
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err

set -e

cd "$SLURM_SUBMIT_DIR"

module load stack/2024-06 python/3.12.8
source "$HOME/.venvs/bs26/bin/activate"

config="$1"
output_dir="results/euler/$SLURM_JOB_ID"

if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    config="$1/${SLURM_ARRAY_TASK_ID}.json"
    if [[ -n "${2:-}" ]]; then
        output_dir="$2/task_${SLURM_ARRAY_TASK_ID}"
    fi
fi

echo "Config: $config"
git rev-parse --short HEAD 2>/dev/null || echo "Git commit unavailable in this checkout"

python -u -m scripts.pipeline_script \
    --config "$config" \
    --output "$output_dir"
