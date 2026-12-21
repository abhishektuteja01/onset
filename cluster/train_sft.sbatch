#!/bin/bash
# LoRA SFT on one H200: `onset sft-train` with settings from [sft.train] (step 11).
#   sbatch -p gpu-short -t 00:40:00 cluster/train_sft.sbatch --out-name smoke --max-steps 4   # smoke test
#   sbatch cluster/train_sft.sbatch                                                            # full run
# Needs runs/sft/train.jsonl on the cluster (cluster/sync.sh push copies it; train cases only, no answers).
# Checkpoints go straight to $ONSET/ckpt/<name>/ on /scratch, so a lost job resumes from the last epoch.
#SBATCH --job-name=onset-sft
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=%x-%j.out

set -uo pipefail
NAME=sft-lora
if [ "${1:-}" = "--out-name" ]; then NAME=$2; shift 2; fi
ONSET=${ONSET:-/scratch/$USER/onset}
OUT=$ONSET/ckpt/$NAME
UV=~/.local/bin/uv
# /scratch is slow for imports: code and venv on node-local /tmp, deleted on exit
WORK=/tmp/$USER-onset-$SLURM_JOB_ID
export UV_CACHE_DIR=/tmp/$USER-uvcache HF_HOME=/tmp/$USER-hf UV_PROJECT_ENVIRONMENT=$WORK/.venv
trap 'rm -rf $WORK' EXIT TERM
mkdir -p $WORK "$OUT" && rsync -a --exclude .venv --exclude ckpt --exclude runs --exclude views "$ONSET/" $WORK/ && cd $WORK || exit 1
[ -f "$ONSET/runs/sft/train.jsonl" ] && mkdir -p runs/sft && cp "$ONSET/runs/sft/train.jsonl" runs/sft/
[ -f runs/sft/train.jsonl ] || { echo "NO_SFT_DATA: run cluster/sync.sh push"; exit 1; }
$UV sync -q --frozen --group train || { echo "SYNC_FAILED"; exit 1; }
echo "NODE $(hostname) OUT=$OUT ARGS=$*"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
$UV run --no-sync python -c "import torch, transformers, peft, fla; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), '| transformers', transformers.__version__, '| peft', peft.__version__, '| fla', fla.__version__)" \
  || { echo "IMPORT_FAILED"; exit 1; }
$UV run --no-sync onset sft-train --out "$OUT" "$@"
STATUS=$?
date +"DONE %T status=$STATUS"
exit $STATUS
