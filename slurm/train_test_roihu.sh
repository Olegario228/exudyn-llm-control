#!/bin/bash
# 15-min check that a model trains on one GH200 with the real settings: memory fits, and how long a step takes.
# Run it before a long train_roihu.sh job, with the same settings:
#   MODEL=Qwen/Qwen2.5-Coder-14B-Instruct VLLM_TRAIN_MEM=0.45 MICRO_BATCH=2 TRAIN_TEMPERATURE=0.8 \
#     sbatch --account=project_XXXXXXX slurm/train_test_roihu.sh
# Also takes INIT_ADAPTER, TRAIN_REWARD and BETA (BETA > 0 adds a reference forward pass: more time and memory).
# Prints seconds per step (multiply by STEPS for the training time) and the peak GPU memory (also on failure).
#SBATCH --job-name=exuctrl-train-test
#SBATCH --partition=gputest
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --gres=gpu:gh200:1
#SBATCH --time=00:15:00
#SBATCH --output=logs/%x-%j.out
set -eo pipefail
source slurm/env_roihu.sh
source slurm/lib_roihu.sh
export HF_HUB_OFFLINE=1
MODEL=${MODEL:?set MODEL, e.g. MODEL=Qwen/Qwen2.5-Coder-14B-Instruct}
print_job_header "train test | $MODEL | from ${INIT_ADAPTER:-base} | reward ${TRAIN_REWARD:-eval} | beta ${BETA:-0} | vLLM mem ${VLLM_TRAIN_MEM:-0.35} | micro-batch ${MICRO_BATCH:-all} | T=${TRAIN_TEMPERATURE:-1.0}"

nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 1000 > "$TMPDIR/gpumem.txt" &
MON=$!
export RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 MASTER_ADDR=localhost MASTER_PORT=$((29500 + SLURM_JOB_ID % 1000))
status=0
python3 scripts/train_grpo.py --model "$MODEL" --max-steps "${STEPS:-6}" \
    ${INIT_ADAPTER:+--init-adapter "$INIT_ADAPTER"} \
    --train-reward "${TRAIN_REWARD:-eval}" --beta "${BETA:-0}" \
    --num-generations "${NUM_GENERATIONS:-8}" --prompts-per-step "${PROMPTS_PER_STEP:-4}" \
    ${MICRO_BATCH:+--micro-batch "$MICRO_BATCH"} \
    --max-completion-length "${MAX_COMPLETION:-1536}" --train-episodes "${TRAIN_EPISODES:-4}" \
    --temperature "${TRAIN_TEMPERATURE:-1.0}" --workers "$WORKERS" \
    --use-vllm --vllm-gpu-memory "${VLLM_TRAIN_MEM:-0.35}" --save-steps 1000 --output-dir "$TMPDIR/grpo" \
    || status=$?
kill "$MON" 2>/dev/null || true   # under set -e, a monitor that already exited must not skip the report
echo "peak GPU memory: $(sort -n "$TMPDIR/gpumem.txt" | tail -n 1) MiB of $(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits) MiB"
if [ "$status" -ne 0 ]; then
    echo "=== train test FAILED (exit $status); look for 'Traceback' / 'OutOfMemoryError' above"
    exit "$status"
fi
echo "=== train test passed"
