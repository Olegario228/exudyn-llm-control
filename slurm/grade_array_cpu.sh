#!/bin/bash
#SBATCH --job-name=exuctrl-grade
#SBATCH --account=project_XXXXXXX
#SBATCH --partition=small
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --time=01:00:00
#SBATCH --array=0-15
#SBATCH --output=logs/%x-%A_%a.out
# Grade completions.jsonl ({"task_id", "completion"} per line) in 16 shards x 64 cores in parallel.
#   sbatch slurm/grade_array_cpu.sh completions.jsonl
#   then: python scripts/grade_rollouts.py --merge graded/ --out runs/graded.jsonl
set -euo pipefail
module load python   # or the module/venv you use on Roihu-CPU (x86_64)
source ~/venvs/exuctrl-cpu/bin/activate
python scripts/grade_rollouts.py "$1" --shard "$SLURM_ARRAY_TASK_ID" --num-shards "${SLURM_ARRAY_TASK_COUNT:-16}" \
    --workers "$SLURM_CPUS_PER_TASK" --out graded/
