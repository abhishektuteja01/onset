#!/bin/bash
# Serve one [[local.models]] model with vLLM on this node and run `onset run-local` next to it,
# so a long batch does not depend on the laptop. Serving settings come from `onset serve-env`.
#   sbatch cluster/run_local.sbatch <model> [run-local args...]
#   sbatch cluster/run_local.sbatch qwen35-4b --modes oncall --limit 3        # smoke test
# ONSET_CMD picks the onset command to run next to the server (default run-local), e.g. the on-call app:
#   sbatch --export=ALL,ONSET_CMD=app cluster/run_local.sbatch qwen35-9b-grpo --case views/dev/... --yes
# The repo copy lives in $ONSET (default /scratch/$USER/onset), synced by cluster/sync.sh. It holds
# views and code only: dev and test answers never leave the laptop (rule 1). Runs are copied to $ONSET/runs/ at the end.
#SBATCH --job-name=onset-local
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out

set -uo pipefail
NAME=$1; shift
ONSET=${ONSET:-/scratch/$USER/onset}
UV=~/.local/bin/uv
# /scratch is slow (a python import there takes minutes): work from a node-local copy, copy runs back at the end
WORK=/tmp/$USER-onset-$SLURM_JOB_ID
export UV_CACHE_DIR=/tmp/$USER-uvcache HF_HOME=/tmp/$USER-hf UV_PROJECT_ENVIRONMENT=$WORK/.venv
mkdir -p $WORK "$ONSET/runs" && rsync -a --exclude .venv --exclude ckpt "$ONSET/" $WORK/ && cd $WORK || exit 1
ENV=/tmp/$USER-vllm-$SLURM_JOB_ID
# save runs, then free node /tmp: per-job venvs left behind filled a shared node's disk (12718040)
save_runs() { rsync -au $WORK/runs/ "$ONSET/runs/" 2>/dev/null && rm -rf $WORK $ENV; }
trap save_runs EXIT TERM  # also on the time limit: finished runs survive, a rerun skips them
$UV sync -q --frozen || { echo "SYNC_FAILED"; exit 1; }
eval "$($UV run -q onset serve-env --model "$NAME")" || { echo "BAD_MODEL $NAME"; exit 1; }
echo "NODE $(hostname) MODEL=$MODEL LORA=${LORA_PATH:-none} PARSER=$PARSER REASONING_PARSER=$REASONING_PARSER ARGS=$*"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
LOG=$HOME/onset_jobs/vllm-$SLURM_JOB_ID.log  # kept after the job ends
mkdir -p $HOME/onset_jobs
$UV venv -q --python 3.12 $ENV
$UV pip install -q --python $ENV/bin/python "$VLLM_SPEC" --torch-backend=$TORCH_BACKEND || { echo "INSTALL_FAILED"; exit 1; }
export PATH=$ENV/bin:$PATH  # vLLM compiles kernels at start and calls ninja from the venv
# a free port of its own: two jobs can share a node, and a fixed port sends one job's requests to the other's model
PORT=$($ENV/bin/python -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
API=http://localhost:$PORT/v1
REASON=(); [ -n "$REASONING_PARSER" ] && REASON=(--reasoning-parser "$REASONING_PARSER")
# a LoRA entry: the base model plus the adapter, served under the entry's name. ckpt/... is read in place from $ONSET;
# anything else is a Hugging Face id, which vLLM downloads
LORA=(); if [ -n "$LORA_PATH" ]; then
  case "$LORA_PATH" in ckpt/*) LORA_PATH=$ONSET/$LORA_PATH
    [ -f "$LORA_PATH/adapter_config.json" ] || { echo "NO_ADAPTER $LORA_PATH"; exit 1; };; esac
  LORA=(--enable-lora --max-lora-rank "$LORA_RANK" --lora-modules "$LORA_NAME=$LORA_PATH"); fi
$ENV/bin/vllm serve "$MODEL" --port $PORT --host 127.0.0.1 --max-model-len "$MAX_LEN" \
  --enable-auto-tool-choice --tool-call-parser "$PARSER" "${REASON[@]}" "${LORA[@]}" \
  --gpu-memory-utilization ${GPU_SHARE:-0.85} $SERVE_ARGS > $LOG 2>&1 &
SERVER=$!
for i in $(seq 1 120); do
  curl -sf --noproxy "*" $API/models >/dev/null && { date +"READY %T port=$PORT"; break; }
  kill -0 $SERVER 2>/dev/null || break
  sleep 10
done
curl -sf --noproxy "*" $API/models >/dev/null || { echo "NOT_READY"; grep -E "Error:" $LOG | tail -5; tail -20 $LOG; exit 1; }
export no_proxy="*" NO_PROXY="*"  # the cluster proxy catches localhost
export LITELLM_LOCAL_MODEL_COST_MAP=True  # no price-list fetch from GitHub
$UV run --no-sync onset local-check --model "$NAME" --api-base $API || { tail -40 $LOG; kill $SERVER; exit 1; }
$UV run --no-sync onset "${ONSET_CMD:-run-local}" --model "$NAME" --api-base $API "$@"
STATUS=$?
kill $SERVER
date +"DONE %T status=$STATUS"
exit $STATUS
