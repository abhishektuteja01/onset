#!/bin/bash
# Pilot: can Explorer serve Qwen3-4B-Instruct-2507 with tool calling on vLLM 0.13 (CUDA 12.8 driver)?
# Serves an OpenAI-compatible API on port 8000 until the job ends; reach it with an SSH tunnel.
#SBATCH --job-name=qwen-serve
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out

set -uo pipefail
echo "NODE $(hostname)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
export UV_CACHE_DIR=/tmp/$USER-uvcache HF_HOME=/tmp/$USER-hf
ENV=/tmp/$USER-vllm
date +"INSTALL_START %T"
~/.local/bin/uv venv -q --python 3.12 $ENV
~/.local/bin/uv pip install -q --python $ENV/bin/python "vllm==0.13.0" --torch-backend=cu128 || { echo "INSTALL_FAILED"; exit 1; }
date +"INSTALL_END %T"
$ENV/bin/python -c "import torch, vllm; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'avail', torch.cuda.is_available(), 'vllm', vllm.__version__)"
$ENV/bin/vllm serve Qwen/Qwen3-4B-Instruct-2507 --port 8000 --host 0.0.0.0 \
  --max-model-len 32768 --enable-auto-tool-choice --tool-call-parser hermes \
  --gpu-memory-utilization 0.85 > /tmp/$USER-vllm.log 2>&1 &
for i in $(seq 1 120); do
  curl -sf --noproxy "*" localhost:8000/v1/models >/dev/null && { date +"READY %T"; break; }
  sleep 10
done
curl -sf --noproxy "*" localhost:8000/v1/models >/dev/null || { echo "NOT_READY"; tail -20 /tmp/$USER-vllm.log; exit 1; }
tail -5 /tmp/$USER-vllm.log
curl -s --noproxy "*" localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
 "model":"Qwen/Qwen3-4B-Instruct-2507","messages":[{"role":"user","content":"What is the CPU of cartservice? Use the tool."}],
 "tools":[{"type":"function","function":{"name":"get_metric","description":"Get one metric","parameters":{"type":"object","properties":{"name":{"type":"string"}},"required":["name"]}}}]}' | head -c 800; echo
echo "TOOLCALL_TEST_DONE"
wait
