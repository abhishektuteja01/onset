#!/bin/bash
# GRPO from the SFT adapter on one H200, vLLM colocated: `onset grpo-train`, settings in [grpo] (step 12).
#   sbatch -p gpu-short -t 01:30:00 cluster/grpo.sbatch --out-name grpo-smoke --max-steps 2   # smoke test
#   sbatch --array=1-3%1 cluster/grpo.sbatch                                                  # full run, 3 chained 8 h jobs
# Each job resumes from the last checkpoint in $ONSET/ckpt/<name>/. Needs views/train/s<seed>/ for [grpo] seeds,
# ckpt/sft-lora/ (adapter + rows.csv) and runs/grpo/reward_table.json (train answers only; cluster/sync.sh push).
#SBATCH --job-name=onset-grpo
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=%x-%A_%a.out

set -uo pipefail
NAME=grpo
if [ "${1:-}" = "--out-name" ]; then NAME=$2; shift 2; fi
ONSET=${ONSET:-/scratch/$USER/onset}
OUT=$ONSET/ckpt/$NAME
UV=~/.local/bin/uv
WORK=/tmp/$USER-onset-$SLURM_JOB_ID
export UV_CACHE_DIR=/tmp/$USER-uvcache HF_HOME=/tmp/$USER-hf UV_PROJECT_ENVIRONMENT=$WORK/.venv
export TRL_EXPERIMENTAL_SILENCE=1  # no no_proxy: the model download needs the cluster proxy, and colocate makes no local HTTP calls
trap 'rm -rf $WORK' EXIT TERM
mkdir -p $WORK "$OUT" && rsync -a --exclude .venv --exclude ckpt --exclude runs --exclude views "$ONSET/" $WORK/ && cd $WORK || exit 1
# train views on node-local disk (the toolkit reads big CSVs at every reset); checkpoints and adapter stay on /scratch
mkdir -p views runs/grpo && rsync -a "$ONSET/views/train" views/ && ln -s "$ONSET/ckpt" ckpt \
  && cp "$ONSET/runs/grpo/reward_table.json" "$ONSET/runs/grpo/pairs.json" runs/grpo/ || { echo "MISSING_INPUTS"; exit 1; }
$UV sync -q --frozen --group grpo || { echo "SYNC_FAILED"; exit 1; }
# torchaudio comes in with vLLM but the text-only run never uses it; if its compiled ops do not load, transformers crashes on import
$UV run --no-sync python -c "import torchaudio" 2>/dev/null || { echo "torchaudio does not load: removing it"; $UV pip uninstall -q torchaudio; }
echo "NODE $(hostname) OUT=$OUT ARGS=$* TASK=${SLURM_ARRAY_TASK_ID:-}"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
$UV run --no-sync python -c "import torch, transformers, trl, vllm, peft; from trl import GRPOTrainer; from vllm import LLM; print('torch', torch.__version__, '| transformers', transformers.__version__, '| trl', trl.__version__, '| vllm', vllm.__version__, '| peft', peft.__version__)" \
  || { echo "IMPORT_FAILED"; exit 1; }
$UV run --no-sync onset grpo-train --out "$OUT" "$@"
STATUS=$?
date +"DONE %T status=$STATUS"
exit $STATUS
