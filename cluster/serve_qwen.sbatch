#!/bin/bash
# Serve one model with vLLM on an Explorer H200 (CUDA 12.8 driver), OpenAI-compatible API on port 8000.
# Reach it with an SSH tunnel. Settings come from the environment, so one script serves every candidate:
#   VLLM_SPEC      pip spec or wheel URL for vLLM          (default: vllm==0.13.0, the pilot setup)
#   TORCH_BACKEND  uv --torch-backend                       (default: cu128)
#   MODEL          Hugging Face id                          (default: Qwen/Qwen3-4B-Instruct-2507)
#   PARSER         vLLM --tool-call-parser                  (default: hermes)
#   SERVE_ARGS     extra vllm serve flags                  (default: none)
#   CHECK_ONLY=1   stop after one tool-call request instead of serving until the job ends
# sbatch --export=ALL,MODEL=Qwen/Qwen3.5-4B,PARSER=qwen3_coder,CHECK_ONLY=1 cluster/serve_qwen.sbatch
#SBATCH --job-name=qwen-serve
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out

set -uo pipefail
VLLM_SPEC=${VLLM_SPEC:-vllm==0.13.0}
TORCH_BACKEND=${TORCH_BACKEND:-cu128}
MODEL=${MODEL:-Qwen/Qwen3-4B-Instruct-2507}
PARSER=${PARSER:-hermes}
CHECK_ONLY=${CHECK_ONLY:-0}
SERVE_ARGS=${SERVE_ARGS:-}
echo "NODE $(hostname) VLLM_SPEC=$VLLM_SPEC TORCH_BACKEND=$TORCH_BACKEND MODEL=$MODEL PARSER=$PARSER"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
export UV_CACHE_DIR=/tmp/$USER-uvcache HF_HOME=/tmp/$USER-hf
ENV=/tmp/$USER-vllm-$SLURM_JOB_ID
date +"INSTALL_START %T"
~/.local/bin/uv venv -q --python 3.12 $ENV
~/.local/bin/uv pip install -q --python $ENV/bin/python "$VLLM_SPEC" --torch-backend=$TORCH_BACKEND || { echo "INSTALL_FAILED"; exit 1; }
date +"INSTALL_END %T"
export PATH=$ENV/bin:$PATH  # vLLM compiles kernels at start and calls ninja from the venv
$ENV/bin/python -c "import torch, vllm; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'avail', torch.cuda.is_available(), 'vllm', vllm.__version__)"
$ENV/bin/vllm serve "$MODEL" --port 8000 --host 0.0.0.0 \
  --max-model-len 32768 --enable-auto-tool-choice --tool-call-parser "$PARSER" \
  --gpu-memory-utilization 0.85 $SERVE_ARGS > $HOME/onset_jobs/vllm-$SLURM_JOB_ID.log 2>&1 &
for i in $(seq 1 120); do
  curl -sf --noproxy "*" localhost:8000/v1/models >/dev/null && { date +"READY %T"; break; }
  sleep 10
done
curl -sf --noproxy "*" localhost:8000/v1/models >/dev/null || { echo "NOT_READY"; tail -40 $HOME/onset_jobs/vllm-$SLURM_JOB_ID.log; exit 1; }
tail -5 $HOME/onset_jobs/vllm-$SLURM_JOB_ID.log
curl -s --noproxy "*" localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
 "model":"'"$MODEL"'","messages":[{"role":"user","content":"What is the CPU of cartservice? Use the tool."}],
 "tools":[{"type":"function","function":{"name":"get_metric","description":"Get one metric","parameters":{"type":"object","properties":{"name":{"type":"string"}},"required":["name"]}}}]}' | head -c 1200; echo
echo "TOOLCALL_TEST_DONE"
[ "$CHECK_ONLY" = 1 ] && { kill %1; exit 0; }
wait
